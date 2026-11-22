#!/usr/bin/env python
"""Streaming-ingest test for the native PJRT plugin's transfer path.

A model load is not an execution workload: it is thousands of host->device
transfers, tens of GB of them, with almost no programs in between.  None of
the executor's reclamation points is reached that way, which is why
`runtime.cc`'s `ingest_account` exists -- a cadence denominated in ingested
BYTES, defaulting to the 8 GB the bench harness has been giving Stage 1's
loads (`scripts/model_bench/adapter_keras_extra.py::_stream_clear`).

This test drives that path with synthetic weights and asserts the
things a flight log has to be able to say afterwards:

  * the cadence ENGAGED, once per `METALJAX_INGEST_CLEAR_MB` of transfer,
    and can be turned off;
  * a load that KEEPS its buffers costs its bytes and no more -- resident
    memory tracks the weights, not the traffic;
  * a load that DROPS them (the churn a converter does when it stages,
    casts and discards) is bounded whatever the volume: MLX's buffer cache
    and the process's resident set both stay flat while tens of GB flow
    through;
  * a load reading a MAPPED file costs its weights and not its weights plus
    the mapping -- the page-cache discipline of the no-panic contract, with
    `METALJAX_INGEST_ADVISE_KB=0` as the control arm;
  * a load that CANNOT fit is refused cleanly (RESOURCE_EXHAUSTED naming
    METALJAX_MEM_BUDGET_MB) by a process that survives to say so -- and,
    in pieces small enough to be admitted on a cached sample, refused AT the
    budget rather than a sample window past it;
  * the same at the MACHINE lines, whose kernel counters this process can
    read afresh only a few times a second: refused at METALJAX_MEM_SYS_MB
    (paced or not) and paced from the free floor on, not a second of load
    past either;
  * and the governor's fast path still TAKEN: program entries inside a
    sample window take no machine reading, a load one per 256 MB;
  * and nothing done about a line the machine is NOT near: growth the
    kernel's counters already hold (a host array, a program's output, one
    big transfer, one big transfer followed at once by small ones) is not
    counted a second time.

Run it from the repo venv (a few GB of transfers, ~2-3 min), on a machine
nothing else is loading heavily: cases 6, 7 and 9 set their lines a margin
from the live state and judge a refusal to within tens of MB.

    plugin-native/../.venv/bin/python plugin-native/ingest_test.py

Exit status is the number of failed checks.  `--child <json>` is how the
parent runs one measurement; nothing else needs it.

`--checkpoint <dir>` is the same path at model scale: every tensor of a real
safetensors checkpoint, mapped and transferred and kept, reporting the load's
peak.  Run that one under the machine lock and `mem_guard.sh`, like any big
load (`notes/ingest-cadence-2026-08-12.md` has the protocol and the numbers).
"""

import glob
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time

_HERE = pathlib.Path(__file__).resolve().parent
_DEFAULT_DYLIB = _HERE / "bazel-bin" / "metal" / "libmetal_pjrt_native.dylib"

# One transfer's size, and how many of them each phase makes.  100 MB is a
# real weight tensor (a 32B model's embedding table is 1.4 GB, its per-layer
# projections 50-500 MB), big enough that MLX takes the alien-buffer path the
# plugin's staging block relies on.
_MB = 100
_HELD = 24        # 2.4 GB kept, as a load keeps its weights
_CHURNED = 100    # 10 GB moved and dropped, as a converter stages and casts
_CLEAR_MB = 512   # the cadence under test (the shipped default is 8192)
# What the small-pieces refusal may overshoot by beyond the piece in hand:
# the interpreter's own growth between the governor's last look and the
# child's.  Measured, the counted build is refused with the footprint 13 MB
# (16 MB pieces) and 62 MB (64 MB) UNDER the budget -- the piece that would
# have crossed it is the one refused (logs/jax0120/ingest/case6/all2.log).
_PIECES_SLACK_MB = 32
# The machine lines (case 7): a line this far from the live counters, and
# what a refusal or the start of pacing may miss it by beyond the piece in
# hand -- other processes' motion during a load that reaches the line in
# ~0.1 s, and the kernel's own pages for ours.
_LINE_MARGIN_MB = 1024
_LINE_SLACK_MB = 128
# The other direction (case 9): grow by this much with no governor reading
# after it, and keep the line this much beyond the growth -- so a governor
# that counts the growth twice sees itself 1.5 GB PAST the line, and one
# that does not has 1.5 GB of room, either way well outside the machine's
# own motion in the seconds a child takes.
_REGROW_MB = 3072
_REGROW_MARGIN_MB = 1536
# ...and the same with NO quiet after the growth: one transfer of this much,
# then eight 16 MB ones at once, with this much real room left after the big
# one -- the shape of every model load, and the one a governor that infers
# what the kernel's copy has not seen gets wrong about half the time
# (logs/jax0120/ingest/review3-semantics/residual2-3e721fd9.log: 8 of 16),
# in this many children per line.
_BTS_MB = 2048
_BTS_MARGIN_MB = 1024
_BTS_TRIALS = 16


# --------------------------------------------------------------------------
# the child: one measurement, printed as JSON on the last line of stdout
# --------------------------------------------------------------------------


def _rss_gb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                         capture_output=True, text=True).stdout.strip()
    return int(out) / 1048576.0


def _machine():
    """(free, file-backed) GB, from the counters the governor itself reads.

    `vm_stat` rather than a ctypes `host_statistics64` so that this file stays
    readable next to a flight log: these are the same two columns
    `mem_guard.sh` derives, and "File-backed pages" is the one both machine
    wedges were drowning in while every metaljax number looked healthy.
    """
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    # NB `vm_stat`'s "Pages free" is already NET of the speculative
    # (read-ahead) pages -- subtracting those again reads negative under a
    # streaming load, which is exactly when this is being read.
    page, free, file_backed = 16384, 0, 0
    for line in out.splitlines():
        if "page size of" in line:
            page = int(line.split()[-2])
        elif line.startswith("Pages free"):
            free = int(line.split()[-1].rstrip("."))
        elif line.startswith("File-backed pages"):
            file_backed = int(line.split()[-1].rstrip("."))
    gb = float(1 << 30)
    return (free * page / gb, file_backed * page / gb)


def child(spec):
    """Transfer `spec['n']` buffers, keeping them or not, and report."""
    import numpy as np
    import jax
    import mlx.core as mx

    gb = float(1 << 30)
    elems = spec["mb"] * (1 << 20) // 2
    host = np.zeros(elems, dtype=jax.numpy.bfloat16.dtype)
    base_rss = _rss_gb()
    held = []
    samples = []
    for i in range(spec["n"]):
        buf = jax.device_put(host)
        # The transfer is synchronous in this plugin, but ask anyway: a lazy
        # handle would make every number below a measurement of nothing.
        buf.block_until_ready()
        if spec["keep"]:
            held.append(buf)
        else:
            del buf
        samples.append((mx.get_active_memory() / gb,
                        mx.get_cache_memory() / gb, _rss_gb()))
    result = {
        "moved_gb": spec["n"] * spec["mb"] / 1024.0,
        "base_rss_gb": base_rss,
        "peak_active_gb": max(s[0] for s in samples),
        "peak_cache_gb": max(s[1] for s in samples),
        "peak_rss_gb": max(s[2] for s in samples),
        "end_active_gb": samples[-1][0],
        "end_cache_gb": samples[-1][1],
        "end_rss_gb": samples[-1][2],
        "held": len(held),
    }
    print(json.dumps(result))
    return 0


# --------------------------------------------------------------------------
# a real checkpoint: the same path, at model scale
# --------------------------------------------------------------------------
#
# `--checkpoint <dir>` streams every tensor of a real safetensors checkpoint
# through the transfer path and KEEPS it, which is a model load minus the
# model: mapped shards on one side, the plugin's staging and the device
# arrays on the other. The header is parsed here rather than through
# `safetensors.numpy` because a bf16 checkpoint has no numpy dtype -- and
# because mmap is the point: the file-backed pages a real load leaves in the
# page cache are half of the VM pressure the ingest cadence exists for.


def _shards(path):
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise SystemExit(f"no .safetensors under {path}")
    return files


def _read_shard(path):
    """Yield (name, numpy view) per tensor, over an mmap of the file."""
    import numpy as np
    import ml_dtypes

    wire = {"BF16": ml_dtypes.bfloat16, "F16": np.float16, "F32": np.float32,
            "F64": np.float64, "I8": np.int8, "I16": np.int16,
            "I32": np.int32, "I64": np.int64, "U8": np.uint8,
            "BOOL": np.bool_}
    with open(path, "rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len))
    base = 8 + header_len
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        dt = wire.get(spec["dtype"])
        if dt is None:
            continue
        start, stop = spec["data_offsets"]
        raw = mm[base + start:base + stop]
        yield name, raw.view(dt).reshape(spec["shape"])


def checkpoint(path):
    """Load every tensor onto the device, reporting the load's memory.

    MJ_INGEST_CAST=1 puts a dtype round trip on the device between the
    transfer and the keep, which is what a real converter does (keras'
    `assign` casts to the variable's policy dtype).  That is the load shape
    where the cadence has something to reclaim: the transfer's own staging
    never enters MLX's buffer cache, but a cast's intermediate does.
    """
    import jax
    import jax.numpy as jnp
    import mlx.core as mx

    gb = float(1 << 30)
    cast = os.environ.get("MJ_INGEST_CAST") == "1"
    # MJ_INGEST_THROTTLE_GBPS caps the CUMULATIVE fill rate (0 = off): the
    # panic-#4/#7/#8 wedge class is rate-sensitive, and the row-9 ladder
    # holds the load below the rate the surviving Stage 1 run filled at.
    # Sleeps only when AHEAD of the budget line -- a slower load pays nothing.
    throttle = float(os.environ.get("MJ_INGEST_THROTTLE_GBPS", "0"))
    # MJ_INGEST_SAMPLE_EVERY=N reads the machine and the RSS (two
    # subprocesses, ~0.1 s) around every Nth tensor rather than every one
    # (1, the default): gemma-4-E2B's 2,011 tensors spend ~220 s in the
    # sampling and 7-16 s in the transfers (logs/jax0120/ingest/ckpt/).
    # `put_s` is the time inside the transfers themselves either way.
    every = max(1, int(os.environ.get("MJ_INGEST_SAMPLE_EVERY", "1")))
    t0 = time.monotonic()
    throttled_s = 0.0
    put_s = 0.0
    base_rss = _rss_gb()
    held = []
    moved = 0
    biggest = 0
    peak_rss = base_rss
    peak_cache = 0.0
    free0, file0 = _machine()
    worst_free, peak_file = free0, file0
    for shard in _shards(path):
        for name, array in _read_shard(shard):
            sample = len(held) % every == 0
            if sample:
                free_now, file_now = _machine()
                worst_free = min(worst_free, free_now)
                peak_file = max(peak_file, file_now)
            if throttle:
                ahead = moved / gb / throttle - (time.monotonic() - t0)
                if ahead > 0:
                    time.sleep(min(ahead, 1.0))
                    throttled_s += min(ahead, 1.0)
            t_put = time.monotonic()
            buf = jax.device_put(array)
            if cast:
                buf = jnp.asarray(buf, jnp.float32).astype(array.dtype)
            buf.block_until_ready()
            put_s += time.monotonic() - t_put
            held.append(buf)
            moved += array.nbytes
            biggest = max(biggest, array.nbytes)
            if sample:
                peak_rss = max(peak_rss, _rss_gb())
            peak_cache = max(peak_cache, mx.get_cache_memory() / gb)
    result = {
        "checkpoint": path,
        "cast": cast,
        "tensors": len(held),
        "moved_gb": moved / gb,
        "largest_gb": biggest / gb,
        "base_rss_gb": base_rss,
        "peak_rss_gb": peak_rss,
        "peak_cache_gb": peak_cache,
        "throttle_gbps": throttle,
        "throttled_s": throttled_s,
        # The page-cache discipline's evidence (the no-panic contract): a load
        # that hands its consumed mapping back keeps the machine's file-backed
        # pages flat and its free list off the floor -- which is the regime
        # neither machine wedge was in.
        "free_gb_start": free0,
        "free_gb_worst": worst_free,
        "file_gb_start": file0,
        "file_gb_peak": peak_file,
        "wall_s": time.monotonic() - t0,
        "put_s": put_s,
        "put_gbps": moved / gb / put_s if put_s > 0 else 0.0,
        "sample_every": every,
        "end_active_gb": mx.get_active_memory() / gb,
        "end_cache_gb": mx.get_cache_memory() / gb,
    }
    print(json.dumps(result), flush=True)
    return 0


# --------------------------------------------------------------------------
# the no-panic contract: the page-cache discipline, and the clean refusal
# --------------------------------------------------------------------------
#
# A checkpoint is read through a MAPPING, and every page it touches stays in
# the page cache afterwards -- 65 GB of it for a 32B model, which is the
# condition BOTH machine wedges were in (panic #7 and panic #9; the second
# was the LAST row of a 34-row battery, so it started in it).  The plugin
# hands those pages back as it consumes them (`runtime/memory.cc
# ::release_page_cache`), and `mapped` below is the same shape at a size that
# fits in a test: a mapped file, transferred tensor by tensor, device copies
# kept.
#
# The measurement is this process's RESIDENT SET, not the machine's
# file-backed page count, and deliberately: the machine's counter moves with
# whatever else is running (and with the write that created the file), while
# RSS answers the question that matters here -- with the discipline off a load
# costs its weights TWICE, once on the device and once in the mapping it read
# them through.


def mapped(path):
    import numpy as np
    import jax

    gb = float(1 << 30)
    chunk = int(os.environ.get("MJ_INGEST_CHUNK_MB", "256")) * (1 << 20)
    mm = np.memmap(path, dtype=np.uint8, mode="r")   # MAP_SHARED, read-only
    base_rss = _rss_gb()
    free0, file0 = _machine()
    held, moved, peak_rss = [], 0, base_rss
    worst_free, peak_file = free0, file0
    for start in range(0, mm.size - chunk + 1, chunk):
        buf = jax.device_put(mm[start:start + chunk])
        buf.block_until_ready()
        held.append(buf)
        moved += chunk
        peak_rss = max(peak_rss, _rss_gb())
        free_now, file_now = _machine()
        worst_free, peak_file = min(worst_free, free_now), max(peak_file,
                                                               file_now)
    print(json.dumps({
        "mapped": path,
        "moved_gb": moved / gb,
        "base_rss_gb": base_rss,
        "peak_rss_gb": peak_rss,
        "grew_gb": peak_rss - base_rss,
        "free_gb_start": free0, "free_gb_worst": worst_free,
        "file_gb_start": file0, "file_gb_peak": peak_file,
        "held": len(held),
    }))
    return 0


def oversize(gb_wanted):
    """Ask for more than the governor will admit, and survive being told no.

    The load that CANNOT fit is the case the contract calls acceptable: a
    clean error, named and attributable, rather than a machine that dies
    trying.  This child transfers 512 MB at a time and keeps every buffer,
    which is what a model load does, until either the request is met or the
    plugin refuses -- and then it prints how far it got and that it is still
    alive to print it.
    """
    import numpy as np
    import jax

    gb = float(1 << 30)
    elems = (512 << 20) // 4
    host = np.zeros(elems, dtype=np.float32)
    held, moved, err = [], 0.0, None
    while moved < gb_wanted:
        try:
            buf = jax.device_put(host)
            buf.block_until_ready()
        except BaseException as exc:                            # noqa: BLE001
            err = " ".join(str(exc).split())
            break
        held.append(buf)
        moved += elems * 4 / gb
    free_now, file_now = _machine()
    print(json.dumps({
        "wanted_gb": gb_wanted,
        "moved_gb": moved,
        "held": len(held),
        "refused": err is not None,
        "error": err,
        "rss_gb": _rss_gb(),
        "free_gb": free_now, "file_gb": file_now,
        "alive": True,
    }))
    return 0


def _footprint_mb():
    """This process's phys_footprint, the number the governor's budget is
    read against (`runtime/memory.cc::read_machine`) -- from
    `proc_pid_rusage`, whose `rusage_info_v2` carries it as the eighth
    64-bit field after the 16-byte uuid."""
    import ctypes

    info = (ctypes.c_uint64 * 32)()
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    if libc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(info)) != 0:
        raise OSError("proc_pid_rusage failed")
    return info[2 + 7] / float(1 << 20)


def baseline():
    """The footprint of a process that has brought the device up and made
    one transfer: what a budget "a little above this process" is above."""
    import numpy as np
    import jax

    jax.device_put(np.ones(16, np.float32)).block_until_ready()
    print(json.dumps({"footprint_mb": _footprint_mb()}))
    return 0


def pieces(mb, cap_mb, dtype="float32"):
    """Keep `mb`-MB transfers until the governor refuses one (or `cap_mb`
    are held), then report the footprint the refusal left.

    The pieces are SMALL -- under the 256 MB that always forces a fresh
    sample -- which is the case a stale sample can be wrong about: inside
    the governor's sample window (METALJAX_MEM_SAMPLE_US) a transfer is
    admitted on the last sample, and the memcpy ingest moves a piece in
    well under a millisecond.  Unless the governor counts what it admitted
    since that sample, a window lets hundreds of MB past the budget.

    `dtype` "float8_e4m3fn" makes them an EMULATED wire: one byte per
    element on the wire, f16 on the device, decoded through a second block
    -- `mb` is then the wire size and each piece costs the device twice it.
    """
    import numpy as np
    import jax

    if dtype == "float32":
        host = np.ones((mb << 20) // 4, np.float32)
    else:
        import ml_dtypes
        host = np.ones(mb << 20, np.uint8).view(getattr(ml_dtypes, dtype))
    held, err = [], None
    t0 = time.monotonic()
    while len(held) * mb < cap_mb:
        try:
            held.append(jax.device_put(host))
        except BaseException as exc:                            # noqa: BLE001
            err = " ".join(str(exc).split())
            break
    secs = time.monotonic() - t0
    print(json.dumps({
        "piece_mb": mb,
        "held_mb": len(held) * mb,
        "secs": secs,
        "footprint_mb": _footprint_mb(),
        "refused": err is not None,
        "error": err,
    }))
    return 0


def _vm_mb():
    """The machine's (claimed, free) in MB, as the governor defines them
    (`runtime/memory.cc::read_machine`), read through `vm_stat`.

    Not through `host_statistics64` from here: for a process that is not an
    Apple platform binary the kernel answers that call afresh only a few
    times a second and otherwise hands back a copy of an earlier answer --
    shared with every such process, the plugin's governor included -- while
    `vm_stat` is a platform binary and always reads the live counters.
    """
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page, n = 16384, {}
    for line in out.splitlines():
        if "page size of" in line:
            page = int(line.split()[-2])
        elif ":" in line:
            key, _, val = line.partition(":")
            try:
                n[key.strip().strip('"')] = int(val.strip().rstrip("."))
            except ValueError:
                pass
    mb = page / float(1 << 20)
    anon = max(n.get("Anonymous pages", 0) - n.get("Pages purgeable", 0), 0)
    claimed = (n.get("Pages wired down", 0) + anon +
               n.get("Pages occupied by compressor", 0)) * mb
    return claimed, n.get("Pages free", 0) * mb   # "free" is net of speculative


def _settled_vm_mb(tol_mb=32, gap_s=0.2, tries=25):
    """`_vm_mb()` once the machine's claimed holds still: two reads `gap_s`
    apart that agree within `tol_mb` (a previous child of several GB can
    still be leaving the counters a second after it exited, and a line set
    from a moving claimed is set from the wrong place).  Returns (claimed,
    free, reads it took); after `tries` the last read stands."""
    a = _vm_mb()
    for n in range(1, tries + 1):
        time.sleep(gap_s)
        b = _vm_mb()
        if abs(b[0] - a[0]) <= tol_mb:
            return b[0], b[1], n
        a = b
    return a[0], a[1], tries


def _spend_fresh_answers():
    """Line up with the kernel's answer window for `host_statistics64`, and
    spend the window's fresh answers.

    The kernel answers that call afresh only a few times per one-second
    window (2-10, machine-wide; `runtime/memory.cc::read_machine`) and
    hands out a copy of the last answer otherwise.  Polling at 1 ms: a run
    of 100 identical answers means a window's fresh answers are spent; the
    next change is the next window opening; 20 identical answers after it
    mean that window's are spent too -- leaving the better part of a second
    in which every reading is a copy of an answer from THIS moment.  A load
    started then sees copies for its whole length, which is the case the
    governor has to get right and the one a build that trusts the counters
    gets wrong.  Left to chance, a fresh answer landing mid-load decided the
    outcome (a build that judged the lines on the kernel's copy passed half
    its runs, logs/jax0120/ingest/fix1/dev/lines-2.log).  What is left behind
    is this moment's answer, so a governor in another process loses nothing
    but a little freshness.  Returns (aligned, milliseconds it took)."""
    import ctypes

    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.mach_host_self.restype = ctypes.c_uint32
    host = libc.mach_host_self()

    def answer():
        buf = (ctypes.c_uint32 * 128)()
        count = ctypes.c_uint32(104)        # HOST_VM_INFO64_COUNT, this SDK
        libc.host_statistics64(host, 4, ctypes.byref(buf), ctypes.byref(count))
        return bytes(buf)[:4 * count.value]

    t0 = time.monotonic()
    prev, same, phase = answer(), 0, 0
    while time.monotonic() - t0 < 3.0:
        time.sleep(0.001)
        got = answer()
        if got != prev:
            prev, same = got, 0
            if phase == 1:
                phase = 2                   # a window opened
            continue
        same += 1
        if phase == 0 and same >= 100:
            phase = 1                       # spent; wait for the next one
        elif phase == 2 and same >= 20:
            return True, round((time.monotonic() - t0) * 1000)
    return False, round((time.monotonic() - t0) * 1000)


def machine_line(kind, margin_mb, piece_mb, cap_mb):
    """Set a MACHINE line `margin_mb` from where the machine stands right
    now -- the ceiling above claimed (`sys`), or the free floor below free
    (`floor`) -- in this process, just before the client that reads it
    exists, then keep `piece_mb` transfers until refused or `cap_mb` are
    held, and report how far past the line the load got.  `sys-paced` is
    the ceiling with the free floor also set ABOVE free, so that every
    transfer is a pressured one, paced and judged on the slow path.

    Set in-process from live counters so the line sits a margin from THIS
    moment's machine, whatever else is running -- once claimed holds still
    (`_settled_vm_mb`).  `over_static_mb` assumes the rest of the machine
    held still while the load ran; `over_live_mb` is the live counter at the
    end, which carries everybody else's motion.  Each is wrong in one
    direction when other processes allocate or free, so the parent judges
    the smaller against the upper bound and the larger against the lower --
    and calls a run where they disagree by more than the slack inconclusive.
    """
    import numpy as np
    import jax

    host = np.ones((piece_mb << 20) // 4, np.float32)
    # A second for the kernel's copy of the counters to turn over: the
    # previous child's memory is gone from the live counters the line is set
    # from, but a copy taken while it lived is what this client's governor
    # would otherwise read first (stale HIGH, so a refusal comes early).
    time.sleep(1.1)
    claimed0, free0, settle_reads = _settled_vm_mb()
    if kind in ("sys", "sys-paced"):
        line = int(claimed0) + margin_mb
        os.environ["METALJAX_MEM_SYS_MB"] = str(line)
        if kind == "sys-paced":
            os.environ["METALJAX_MEM_FREE_FLOOR_MB"] = str(int(free0) + 4096)
    else:
        line = max(1, int(free0) - margin_mb)
        os.environ["METALJAX_MEM_FREE_FLOOR_MB"] = str(line)
    dev = jax.devices("metal")[0]          # the client reads the line here
    jax.device_put(np.ones(4, np.float32), dev).block_until_ready()
    aligned, align_ms = _spend_fresh_answers()
    claimed1, free1 = _vm_mb()     # vm_stat does not spend the kernel's answers
    fp0 = _footprint_mb()
    held, err = [], None
    t0 = time.monotonic()
    while len(held) * piece_mb < cap_mb:
        try:
            held.append(jax.device_put(host, dev))
        except BaseException as exc:                            # noqa: BLE001
            err = " ".join(str(exc).split())
            break
    secs = time.monotonic() - t0
    grew = _footprint_mb() - fp0
    claimed2, free2 = _vm_mb()
    sys_line = kind != "floor"
    if sys_line:
        over_static = grew - (line - claimed1)
        over_live = claimed2 - line
    else:
        over_static = grew - (free1 - line)
        over_live = line - free2
    print(json.dumps({
        "kind": kind, "line_mb": line, "margin_mb": margin_mb,
        "piece_mb": piece_mb, "held_mb": len(held) * piece_mb,
        "grew_mb": round(grew), "secs": round(secs, 3), "fp0_mb": fp0,
        "room_at_start_mb": round(line - claimed1 if sys_line
                                  else free1 - line),
        "over_static_mb": round(over_static), "over_live_mb": round(over_live),
        "settle_reads": settle_reads,
        "aligned": aligned, "align_ms": align_ms,
        "refused": err is not None, "error": err,
    }))
    return 0


def entries(n):
    """`n` calls of a tiny jitted program, back to back, after a warm-up:
    the dispatch-bound shape where the governor's admit at program entry has
    to stay a few loads and a compare (its fast path).  The parent reads the
    per-execute `gov_samples=` of METALJAX_DEBUG's stats line."""
    import numpy as np
    import jax

    f = jax.jit(lambda x: x * 2.0 + 1.0)
    x = jax.device_put(np.ones(256, np.float32))
    np.asarray(f(x))
    print("ENTRIES-BEGIN", file=sys.stderr, flush=True)
    t0 = time.monotonic()
    for _ in range(n):
        x = f(x)
    np.asarray(x)
    print(json.dumps({"calls": n, "secs": time.monotonic() - t0}))
    return 0


def churn_puts(piece_mb, total_mb):
    """`total_mb` of `piece_mb` transfers, each dropped as soon as it is made
    (the footprint stays flat): what the governor's count alone decides."""
    import numpy as np
    import jax

    host = np.ones((piece_mb << 20) // 4, np.float32)
    t0 = time.monotonic()
    for _ in range(total_mb // piece_mb):
        jax.device_put(host).block_until_ready()
    print(json.dumps({"moved_mb": total_mb, "secs": time.monotonic() - t0}))
    return 0


def regrowth(kind, grow, g_mb, margin_mb):
    """Grow this process by `g_mb` with NO governor reading after the growth,
    then check that a line the machine is still `margin_mb` away from is not
    acted on: a tiny program's entry and eight 16 MB transfers, timed.

    The line is set from live counters before the client exists, `g_mb +
    margin_mb` from where the machine stands: the ceiling above claimed
    (`sys`), the free floor below free (`floor`), or the squeeze line -- a
    quarter of the floor -- below free (`squeeze`, so free starts under the
    soft floor, the warm-page-cache normal).  The growth is a touched host
    array (`host`), one program's output (`device`), or one big transfer
    (`put`, whose host copy exists before the line is set).  Then a second of
    quiet, so the kernel's next answer has seen the growth, and the fresh
    answers of the window after it are spent (`_spend_fresh_answers`): every
    reading from there on is a copy that HOLDS the growth.  A governor that
    counts that growth a second time sees the line `g_mb` nearer than it
    is.  The parent reads the governor's meter lines between the
    REGROWTH-CHECK and REGROWTH-END markers.

    The floor and squeeze lines sit BELOW free, so they need free above
    `g_mb + margin_mb`: with less (a warm page cache) both are shrunk in
    proportion to fit, and below 768 MB of growth the child sets no line
    and says so (`setup_error`) -- a line at or under zero would turn the
    floor OFF and pass with nothing to act on."""
    import numpy as np
    import jax
    import jax.numpy as jnp

    n = (g_mb << 20) // 4
    staged = np.ones(n, np.float32) if grow == "put" else None
    time.sleep(1.1)    # the previous child's memory out of the kernel's copy
    claimed0, free0, _ = _settled_vm_mb()
    setup_error = None
    if kind != "sys" and int(free0) < g_mb + margin_mb + 512:
        need = 512 + 768 * (g_mb + margin_mb) // g_mb
        scale = max(0.0, (int(free0) - 512) / float(g_mb + margin_mb))
        g_mb, margin_mb = int(g_mb * scale), int(margin_mb * scale)
        if g_mb < 768:
            setup_error = (f"cannot set up: free {int(free0)} MB, the {kind} "
                           f"line needs at least {need} MB")
        n = (g_mb << 20) // 4
        if staged is not None:
            staged = staged[:n]
    if kind == "sys":
        line = int(claimed0) + g_mb + margin_mb
        os.environ["METALJAX_MEM_SYS_MB"] = str(line)
    elif kind == "floor":
        line = int(free0) - g_mb - margin_mb
    else:
        line = 4 * (int(free0) - g_mb - margin_mb)
    if setup_error is not None:
        print(json.dumps({"kind": kind, "grow": grow, "free0_mb": int(free0),
                          "setup_error": setup_error}))
        return 0
    if kind != "sys":
        os.environ["METALJAX_MEM_FREE_FLOOR_MB"] = str(line)
    dev = jax.devices("metal")[0]          # the client reads the line here
    x = jax.device_put(np.ones(4, np.float32), dev)
    tiny = jax.jit(lambda v: v * 2.0).lower(x).compile()
    np.asarray(tiny(x))
    if grow == "device":
        big = jax.jit(lambda v: jnp.zeros((n,), jnp.float32) + v[0]
                      ).lower(x).compile()
    piece = np.ones((16 << 20) // 4, np.float32)
    fp0 = _footprint_mb()
    time.sleep(0.05)   # past the sample window: the growth's own call reads
    if grow == "host":
        keep = np.ones(n, np.float32)
    elif grow == "device":
        keep = big(x)
    else:
        keep = jax.device_put(staged, dev)
    time.sleep(1.2)    # no reading; the kernel's window turns over
    fp1 = _footprint_mb()
    aligned, align_ms = _spend_fresh_answers()
    claimed1, free1 = _vm_mb()
    room = (line - claimed1 if kind == "sys" else
            free1 - line if kind == "floor" else free1 - line / 4)
    print("REGROWTH-CHECK", flush=True)
    err = None
    t = time.perf_counter()
    try:
        np.asarray(tiny(x))
    except BaseException as exc:                                # noqa: BLE001
        err = " ".join(str(exc).split())
    tiny_ms = (time.perf_counter() - t) * 1e3
    held, put_ms = [], []
    while err is None and len(held) < 8:
        t = time.perf_counter()
        try:
            held.append(jax.device_put(piece, dev))
        except BaseException as exc:                            # noqa: BLE001
            err = " ".join(str(exc).split())
        put_ms.append(round((time.perf_counter() - t) * 1e3, 2))
    print("REGROWTH-END", flush=True)
    del keep, staged
    print(json.dumps({
        "kind": kind, "grow": grow, "g_mb": g_mb, "margin_mb": margin_mb,
        "line_mb": line, "free0_mb": int(free0), "setup_error": None,
        "grew_mb": round(fp1 - fp0),
        "room_mb": round(room), "aligned": aligned, "align_ms": align_ms,
        "tiny_ms": round(tiny_ms, 2), "put_ms": put_ms, "held": len(held),
        "refused": err is not None, "error": err,
    }))
    return 0


def big_then_small(kind, x_mb, margin_mb):
    """One `x_mb` transfer and then eight 16 MB ones AT ONCE, under a line
    that leaves `margin_mb` of real room after the big one: the ceiling
    `x_mb + margin_mb` above claimed (`sys`), or the free floor that far
    below free (`floor`).  No quiet and no reading of anyone's between the
    big transfer and the small ones -- the shape of a model load.  A
    governor that counts the big transfer twice sees itself `x_mb -
    margin_mb` past the line at the first small transfer.  The transfers
    are bracketed by BTS-BEGIN / BTS-END markers on stdout, where the
    governor's lines go.

    One trial per process, and the sequence is review3-semantics/
    residual.py's on purpose: nothing between the client's first reading
    and the big transfer but a second of quiet.  Even a `vm_stat` in that
    second -- a platform binary's page-counter read, which the kernel does
    not rate-limit -- hid the double count it exists to find (0 of 8 trials
    against 5 of 8 without: logs/jax0120/ingest/fix3/dev/
    residual_var.log, RV_VMSTAT), so the room is read once, AFTER."""
    import numpy as np
    import jax

    staged = np.ones((x_mb << 20) // 4, np.float32)
    time.sleep(1.1)
    claimed0, free0, _ = _settled_vm_mb()
    if kind == "sys":
        line = int(claimed0) + x_mb + margin_mb
        os.environ["METALJAX_MEM_SYS_MB"] = str(line)
    else:
        line = int(free0) - x_mb - margin_mb
        if line <= 0:
            print(json.dumps({"kind": kind, "free0_mb": int(free0),
                              "setup_error": f"cannot set up: free "
                              f"{int(free0)} MB, the floor line needs more "
                              f"than {x_mb + margin_mb} MB"}))
            return 0
        os.environ["METALJAX_MEM_FREE_FLOOR_MB"] = str(line)
    dev = jax.devices("metal")[0]          # the client reads the line here
    np.asarray(jax.device_put(np.ones(4, np.float32), dev))
    piece = np.ones((16 << 20) // 4, np.float32)
    time.sleep(1.2)
    print("BTS-BEGIN", flush=True)
    big, err, put_ms, held = None, None, [], []
    t = time.perf_counter()
    try:
        big = jax.device_put(staged, dev)
    except BaseException as exc:                                # noqa: BLE001
        err = "the big transfer: " + " ".join(str(exc).split())
    big_ms = (time.perf_counter() - t) * 1e3
    while err is None and len(held) < 8:
        t = time.perf_counter()
        try:
            held.append(jax.device_put(piece, dev))
        except BaseException as exc:                            # noqa: BLE001
            err = " ".join(str(exc).split())
        put_ms.append(round((time.perf_counter() - t) * 1e3, 2))
    print("BTS-END", flush=True)
    claimed1, free1 = _vm_mb()
    # The room left once everything is in -- what the eight 16 MB transfers
    # were judged against, less themselves.
    room = line - claimed1 if kind == "sys" else free1 - line
    print(json.dumps({"kind": kind, "x_mb": x_mb, "margin_mb": margin_mb,
                      "line_mb": line, "free0_mb": int(free0),
                      "setup_error": None, "room_after_mb": round(room),
                      "big_ms": round(big_ms, 1), "put_ms": put_ms,
                      "held": len(held), "refused": err is not None,
                      "error": err}))
    del big, held
    return 0


# --------------------------------------------------------------------------
# the parent
# --------------------------------------------------------------------------


def run(name, n, keep, clear_mb, dylib):
    env = dict(os.environ)
    env.update(JAX_PLATFORMS="metal", METALJAX_PLUGIN_PATH=str(dylib),
               METALJAX_INGEST_CLEAR_MB=str(clear_mb),
               # The cadence narrates itself here; the parent counts the
               # lines, which is exactly what a load's flight log does.
               METALJAX_MEMDBG="1")
    spec = {"n": n, "mb": _MB, "keep": keep}
    proc = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve()),
         "--child", json.dumps(spec)],
        capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        print(f"FAIL {name}: child exited {proc.returncode}\n{proc.stderr}")
        return None, 0
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    clears = sum(1 for ln in lines if "ingest clear #" in ln)
    try:
        result = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        print(f"FAIL {name}: child printed no result\n{proc.stdout[-2000:]}")
        return None, 0
    result["clears"] = clears
    result["name"] = name
    return result, clears


def run_child(argv, dylib, streams=None, **extra):
    """One child in a mode of its own (`--mapped`, `--oversize`), as JSON.
    `streams`, a dict, receives the child's stdout and stderr."""
    env = dict(os.environ)
    env.update(JAX_PLATFORMS="metal", METALJAX_PLUGIN_PATH=str(dylib),
               METALJAX_MEMDBG="1")
    env.update(extra)
    proc = subprocess.run(
        [sys.executable, str(pathlib.Path(__file__).resolve())] + argv,
        capture_output=True, text=True, env=env)
    if streams is not None:
        streams.update(stdout=proc.stdout, stderr=proc.stderr)
    if proc.returncode != 0:
        print(f"FAIL {argv}: child exited {proc.returncode}\n"
              f"{proc.stderr[-2000:]}")
        return None
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    try:
        result = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        print(f"FAIL {argv}: no result\n{proc.stdout[-2000:]}")
        return None
    result["released_lines"] = sum(1 for ln in lines if "released=" in ln)
    return result


def _make_file(path, gb):
    """A file of `gb` gigabytes, written once and reused.

    Contents do not matter (nothing reads them for their values) but the SIZE
    does: the arms below compare a resident set against it, so the file has to
    be real bytes rather than a hole.
    """
    want = int(gb * (1 << 30))
    if path.exists() and path.stat().st_size == want:
        return path
    chunk = bytes(1 << 24)
    with open(path, "wb") as fh:
        written = 0
        while written < want:
            n = min(len(chunk), want - written)
            fh.write(chunk[:n])
            written += n
    return path


def _expected_clears(n):
    """How often the cadence can fire when transfers arrive `_MB` at a time.

    A transfer is charged whole, so the budget is crossed by the first one to
    reach it and the effective period is `_CLEAR_MB` rounded UP to a whole
    transfer -- 600 MB here, not 512.  Weights are far from uniform in a real
    checkpoint, so this exactness is the synthetic test's alone; what the
    cadence promises a load is a clear at least every `_CLEAR_MB` plus one
    tensor.
    """
    period = -(-_CLEAR_MB // _MB) * _MB
    return (n * _MB) // period


def main():
    dylib = pathlib.Path(os.environ.get("METALJAX_PLUGIN_PATH",
                                        _DEFAULT_DYLIB))
    if not dylib.exists():
        print(f"no plugin at {dylib} (bazel build //metal:...)")
        return 1
    failures = 0
    log = []

    def check(ok, what, detail=""):
        nonlocal failures
        print(f"{'ok  ' if ok else 'FAIL'} {what}{'  ' + detail if detail else ''}")
        if not ok:
            failures += 1

    # ---- 1. a load that keeps its weights ---------------------------------
    held, clears = run("held", _HELD, True, _CLEAR_MB, dylib)
    if held is None:
        return 1
    log.append(held)
    want_clears = _expected_clears(_HELD)
    check(clears == want_clears,
          f"held: cadence fired once per {_CLEAR_MB} MB of transfer",
          f"{clears} clears, expected {want_clears}")
    # The bytes are the model's; the transfer path may not add a second copy
    # of them.  One in-flight staging block (100 MB) plus the interpreter's
    # own base is all the headroom this allows.
    predicted = held["moved_gb"] + held["base_rss_gb"] + 2 * _MB / 1024.0
    check(held["peak_rss_gb"] <= predicted,
          "held: resident set is the weights plus one transfer",
          f"peak {held['peak_rss_gb']:.2f} GB <= predicted {predicted:.2f}")
    check(held["peak_cache_gb"] < 0.25,
          "held: MLX's buffer cache stays empty",
          f"peak {held['peak_cache_gb'] * 1024:.0f} MB")

    # ---- 2. a load that drops them ----------------------------------------
    churn, clears = run("churn", _CHURNED, False, _CLEAR_MB, dylib)
    if churn is None:
        return 1
    log.append(churn)
    want_clears = _expected_clears(_CHURNED)
    check(clears == want_clears,
          f"churn: cadence fired once per {_CLEAR_MB} MB of transfer",
          f"{clears} clears over {churn['moved_gb']:.1f} GB moved, "
          f"expected {want_clears}")
    # THE bound this test exists for: 10 GB through the transfer path with
    # nothing kept must cost what one transfer costs.  A cache that grew with
    # the traffic (the failure this cadence guards against) would show here
    # as a peak proportional to `moved_gb`.
    bound = churn["base_rss_gb"] + 4 * _MB / 1024.0
    check(churn["peak_rss_gb"] <= bound,
          "churn: resident set is flat under 10 GB of traffic",
          f"peak {churn['peak_rss_gb']:.2f} GB <= bound {bound:.2f}")
    check(churn["peak_cache_gb"] < 0.25,
          "churn: MLX's buffer cache stays empty",
          f"peak {churn['peak_cache_gb'] * 1024:.0f} MB")
    check(churn["end_active_gb"] < 0.25,
          "churn: nothing is still held at the end",
          f"{churn['end_active_gb'] * 1024:.0f} MB active")

    # ---- 3. the knob ------------------------------------------------------
    off, clears = run("off", _HELD, False, 0, dylib)
    if off is None:
        return 1
    log.append(off)
    check(clears == 0, "METALJAX_INGEST_CLEAR_MB=0 disables the cadence",
          f"{clears} clears")

    # ---- 4. the page-cache discipline (the no-panic contract) -------------
    #
    # Two arms over the SAME mapped file, one variable apart.  A load that
    # hands its consumed pages back grows by its weights; one that does not
    # grows by its weights AND the mapping it read them through -- which at
    # model scale is the 65 GB of file-backed pages both machine wedges were
    # sitting in.
    tmp = pathlib.Path(os.environ.get("MJ_INGEST_TMP",
                                      tempfile.gettempdir())) / "mj-mapped.bin"
    size_gb = float(os.environ.get("MJ_INGEST_MAP_GB", "4"))
    _make_file(tmp, size_gb)
    on = run_child(["--mapped", str(tmp)], dylib)
    offarm = run_child(["--mapped", str(tmp)], dylib,
                       METALJAX_INGEST_ADVISE_KB="0")
    if on is None or offarm is None:
        return 1
    log += [on, offarm]
    # The device copies alone.  A tolerance of a quarter of a gigabyte covers
    # the interpreter's own growth and one in-flight chunk.
    want = on["moved_gb"] + 0.25
    check(on["grew_gb"] <= want,
          "mapped: a load costs its weights, not its weights plus its file",
          f"grew {on['grew_gb']:.2f} GB over {on['moved_gb']:.2f} GB moved "
          f"(<= {want:.2f})")
    # ...and the control, which is what says the number above is the
    # discipline's doing: the same load with the release turned off carries
    # the mapping too.
    check(offarm["grew_gb"] > on["grew_gb"] + 0.5 * on["moved_gb"],
          "mapped: METALJAX_INGEST_ADVISE_KB=0 keeps the pages (the control)",
          f"grew {offarm['grew_gb']:.2f} GB against {on['grew_gb']:.2f}")

    # ---- 5. a load that cannot fit is refused, not survived ---------------
    #
    # The contract's "acceptable" branch.  The budget is set to a couple of
    # gigabytes above what this process already holds, and then far more than
    # that is asked for: what must come back is a RESOURCE_EXHAUSTED naming
    # the variable, from a process that is still alive to report it.
    budget_mb = int((_rss_gb() + 2.0) * 1024)
    big = run_child(["--oversize", "16"], dylib,
                    METALJAX_MEM_BUDGET_MB=str(budget_mb),
                    METALJAX_MEM_STALL_MS="0")
    if big is None:
        return 1
    log.append(big)
    check(big["refused"] and big["alive"],
          "oversize: the load is refused and the process survives",
          f"{big['moved_gb']:.1f} of {big['wanted_gb']} GB moved, "
          f"{big['held']} buffers held")
    check(bool(big["error"]) and "RESOURCE_EXHAUSTED" in big["error"] and
          "METALJAX_MEM_BUDGET_MB" in big["error"],
          "oversize: the error is RESOURCE_EXHAUSTED and names the budget",
          (big["error"] or "")[:90])
    check(big["moved_gb"] < 16.0,
          "oversize: it stopped before the machine did",
          f"stopped at {big['moved_gb']:.1f} GB under a "
          f"{budget_mb / 1024:.1f} GB budget")

    # ---- 6. ...and stops AT the budget when the pieces are small ----------
    #
    # 512 MB pieces (above) always force a fresh sample.  Pieces under 256 MB
    # are admitted on the last one inside its window, and with the memcpy
    # ingest a window is hundreds of MB of transfer: what has to hold is that
    # the governor counts what it admitted since the sample, so the load is
    # refused at the budget -- give or take the piece in hand -- and not a
    # window's worth past it (logs/jax0120/layouts/review3-regr/
    # overshoot.log: 200-250 MB past a 3 GB budget before the count).  The
    # budget is a gigabyte above what this very kind of child holds once the
    # device is up, measured first by a child of its own.
    #
    # Twice: at the shipped 20 ms window, and at a 1 s one.  How far a stale
    # window overshoots depends on where the windows happen to fall against
    # the moment the budget is crossed -- the uncounted builds passed the
    # 20 ms arm in 8 of 16 runs (logs/jax0120/ingest/case6/all2.log) -- and
    # a whole second of transfers is the whole load, so the long arm is the
    # deterministic one (16 of 16 failed there).  With the count the window
    # does not matter: the allowance runs out at the budget whatever its
    # length.
    base = run_child(["--baseline"], dylib)
    if base is None:
        return 1
    small_budget = int(base["footprint_mb"]) + 1024
    for window_us in ("20000", "1000000"):
        for piece in (16, 64):
            got = run_child(["--pieces", str(piece), "4096"], dylib,
                            METALJAX_MEM_BUDGET_MB=str(small_budget),
                            METALJAX_MEM_SAMPLE_US=window_us,
                            METALJAX_MEM_STALL_MS="0")
            if got is None:
                return 1
            got.update(budget_mb=small_budget, sample_us=int(window_us))
            log.append(got)
            what = f"{piece} MB pieces, {int(window_us) // 1000} ms window"
            check(got["refused"] and bool(got["error"]) and
                  "RESOURCE_EXHAUSTED" in got["error"] and
                  "METALJAX_MEM_BUDGET_MB" in got["error"],
                  f"{what}: refused with RESOURCE_EXHAUSTED naming the "
                  f"budget", (got["error"] or "never refused")[:90])
            limit = small_budget + piece + _PIECES_SLACK_MB
            check(got["footprint_mb"] <= limit,
                  f"{what}: refused at the budget, not a window past it",
                  f"footprint {got['footprint_mb']:.0f} MB <= {limit} "
                  f"(budget {small_budget} + {piece} + {_PIECES_SLACK_MB}), "
                  f"{got['held_mb']} MB held")
    # ...and an EMULATED wire, whose transfer costs the device more than its
    # wire bytes (f8: 1 byte staged, 2 decoded beside it, 2 kept), so what the
    # governor counts per transfer has to be that peak: counting the wire
    # alone carried a third of each piece as headroom it did not have.  Only
    # a long window shows it -- at the shipped ones the f8 decode (~30 ns an
    # element) spaces the pieces past the window, and a fresh sample sees
    # everything (logs/jax0120/ingest/review2-regression/f8pieces.log) -- so
    # this arm runs at an effectively infinite one, where every sample is
    # one the allowance ran out on.  The room is 1280 MB because of what a
    # wire-bytes count then does: each 256 MB allowance lets 512 MB onto the
    # device, so 1280 -> 768 -> 256 -> 256 MB PAST the budget, where counting
    # the peak stops at it (the probe that found it, 194 MB past:
    # logs/jax0120/ingest/review1-semantics/gov-probes.log, `f8 w=inf`).
    f8_budget = int(base["footprint_mb"]) + 1280
    got = run_child(["--pieces", "16", "4096", "float8_e4m3fn"], dylib,
                    METALJAX_MEM_BUDGET_MB=str(f8_budget),
                    METALJAX_MEM_SAMPLE_US="1000000000",
                    METALJAX_MEM_STALL_MS="0")
    if got is None:
        return 1
    got.update(budget_mb=f8_budget, sample_us=10 ** 9)
    log.append(got)
    what = "16 MB f8 pieces, infinite window"
    check(got["refused"] and bool(got["error"]) and
          "METALJAX_MEM_BUDGET_MB" in (got["error"] or ""),
          f"{what}: refused naming the budget",
          (got["error"] or "never refused")[:90])
    limit = f8_budget + 3 * 16 + _PIECES_SLACK_MB
    check(got["footprint_mb"] <= limit,
          f"{what}: each transfer counts its device peak, not its wire",
          f"footprint {got['footprint_mb']:.0f} MB <= {limit} (budget "
          f"{f8_budget} + 3 x 16 + {_PIECES_SLACK_MB}), "
          f"{got['held_mb']} wire MB held")

    # ---- 7. ...and the MACHINE lines, whose counters are a second stale ----
    #
    # METALJAX_MEM_SYS_MB and the free floor are read against the kernel's
    # page counters, which a process like this one may read afresh only a
    # few times a second (`runtime/memory.cc::read_machine`): the rest of the
    # time it gets a copy up to a second old.  Counting admits (case 6) does
    # not help there -- a new sample re-reads the same stale copy -- and the
    # memcpy ingest moves gigabytes in that second: a build that judged the
    # lines on the kernel's copy loaded the whole 8 GB cap under a ceiling
    # set 1 GB above claimed, and moved 4 GB past a floor set 1 GB under free
    # without pacing once (logs/jax0120/ingest/review1-semantics/
    # gov-probes3.log).  The governor reads the page counts live now
    # (`read_machine`).  Each child sets its line a margin from the live
    # counters just before its client exists, so other processes' memory
    # stays out of the margin.
    #
    # Both estimates of where the load stopped (`machine_line`) are judged,
    # and a run where they disagree by more than the slack -- other memory
    # moving under the load, which no bound on either can see through -- is
    # run once more before it is judged; a second disagreement fails as
    # inconclusive rather than passing on the kinder estimate (the before
    # arm once "passed" the precision check at -14 MB live while 3.1 GB past
    # the line by its own count, the previous child's memory leaving:
    # logs/jax0120/ingest/review3-regression/ingest-before-d9f1ed5f.log).
    #
    # The third arm is the ceiling with the free floor set ABOVE free, so
    # that every transfer is a pressured one (paced, and admitted on the slow
    # path against a cached sample): there the count of re-reads that the
    # bytes admitted since that sample forced (memory.cc `admit_checked`,
    # `reread=` on the refusal's meter line) must not be zero.
    def line_run(argv, **extra):
        for attempt in (1, 2):
            streams = {}
            got = run_child(argv, dylib, streams=streams, **extra)
            if got is None:
                return None, streams
            got["attempt"] = attempt
            split = abs(got["over_static_mb"] - got["over_live_mb"])
            got["inconclusive"] = split > _LINE_SLACK_MB
            if not got["inconclusive"]:
                return got, streams
            print(f"note {argv[1]} line: static {got['over_static_mb']} and "
                  f"live {got['over_live_mb']} MB disagree by more than "
                  f"{_LINE_SLACK_MB} MB (attempt {attempt})")
        return got, streams

    for arm, window_us in (("sys", "20000"), ("sys", "1000000"),
                           ("sys-paced", "1000000")):
        extra = {"METALJAX_MEM_SAMPLE_US": window_us,
                 "METALJAX_MEM_STALL_MS": "0"}
        got, streams = line_run(["--machine-line", arm, str(_LINE_MARGIN_MB),
                                 "16", str(4 * _LINE_MARGIN_MB)], **extra)
        if got is None:
            return 1
        got.update(sample_us=int(window_us), arm=arm)
        what = (f"sys ceiling, 16 MB pieces, {int(window_us) // 1000} ms window"
                f"{', paced from the floor' if arm == 'sys-paced' else ''}")
        rereads = [int(m.group(1)) for m in re.finditer(
            r"\[metaljax-gov\] refused: .* reread=(\d+)", streams["stdout"])]
        got.update(rereads=rereads[-1] if rereads else None)
        log.append(got)
        check(got["refused"] and bool(got["error"]) and
              "RESOURCE_EXHAUSTED" in got["error"] and
              "METALJAX_MEM_SYS_MB" in got["error"],
              f"{what}: refused with RESOURCE_EXHAUSTED naming the ceiling",
              (got["error"] or "never refused")[:90])
        check(not got["inconclusive"],
              f"{what}: the two estimates of where it stopped agree",
              f"static {got['over_static_mb']}, live {got['over_live_mb']} "
              f"MB (within {_LINE_SLACK_MB}; attempt {got['attempt']}, "
              f"claimed settled in {got['settle_reads']} reads)")
        over = min(got["over_static_mb"], got["over_live_mb"])
        check(over <= 16 + _LINE_SLACK_MB,
              f"{what}: refused at the ceiling, not a second of load past it",
              f"{over} MB past it (static {got['over_static_mb']}, live "
              f"{got['over_live_mb']}; <= 16 + {_LINE_SLACK_MB}), "
              f"{got['held_mb']} MB held of {got['room_at_start_mb']} MB room")
        # ...and not BEFORE it either: a governor that counts growth the
        # kernel's copy already holds refuses early (case 9 is that
        # direction in full).  The larger of the two estimates, as the
        # smaller is judged above.
        short = max(got["over_static_mb"], got["over_live_mb"])
        check(short >= -(2 * 16 + _LINE_SLACK_MB),
              f"{what}: refused at the ceiling, not short of it",
              f"{short} MB past it (static {got['over_static_mb']}, live "
              f"{got['over_live_mb']}; >= -(2 x 16 + {_LINE_SLACK_MB}))")
        if arm == "sys-paced":
            check(bool(got["rereads"]),
                  f"{what}: the admits since a cached sample were read "
                  f"before the line was judged",
                  f"{got['rereads']} re-reads by the refusal "
                  f"({len(rereads)} refusal lines)")
    # The floor is the SOFT line: nothing is refused there, the load is
    # paced (METALJAX_MEM_THROTTLE_KBPS) -- and the pacing has to start when
    # the load reaches the floor, not when the counters next catch up with
    # it.  The governor's "pressure" meter line says where: its `foot=` is
    # this process's footprint at the moment it engaged.  The control arm
    # (the floor at 1 MB) must not engage at all.
    floor_runs = {}
    for arm, extra in (("floor", {}),
                       ("control", {"METALJAX_MEM_FREE_FLOOR_MB": "1"})):
        streams = {}
        argv = (["--machine-line", "floor", str(_LINE_MARGIN_MB), "16",
                 str(4 * _LINE_MARGIN_MB)] if arm == "floor" else
                ["--pieces", "16", str(4 * _LINE_MARGIN_MB)])
        got = run_child(argv, dylib, streams=streams, **extra)
        if got is None:
            return 1
        press = [ln for ln in streams["stdout"].splitlines()
                 if "[metaljax-gov] pressure:" in ln]
        got.update(arm=arm, pressure_lines=len(press),
                   first_pressure=press[0] if press else None)
        log.append(got)
        floor_runs[arm] = (got, press)
    got, press = floor_runs["floor"]
    check(len(press) > 0,
          "free floor, 16 MB pieces: the load is paced past the floor",
          f"{len(press)} pressure lines, {got['held_mb']} MB in "
          f"{got['secs']:.2f} s")
    if press:
        m = re.search(r" foot=([\d.]+)G", press[0])
        foot = float(m.group(1)) * 1024 if m else float("inf")
        # `foot=` is the footprint in GB to one decimal, hence the 52 MB.
        limit = got["fp0_mb"] + got["room_at_start_mb"] + 16 + \
            _LINE_SLACK_MB + 52
        check(foot <= limit,
              "free floor: pacing engages AT the floor, not a second later",
              f"first pressure at footprint {foot:.0f} MB <= {limit:.0f} "
              f"(start {got['fp0_mb']:.0f} + room "
              f"{got['room_at_start_mb']} + 16 + {_LINE_SLACK_MB} + 52)")
        # ...and not from the start.  Only coarsely: the free list moves by
        # hundreds of MB in the tens of ms between the kernel's copy and
        # `vm_stat` on a machine doing anything else (a ~250 MB early start
        # with nothing wrong, logs/jax0120/ingest/fix2/suites/
        # ingest-final-3e721fd9-r3.log), and case 9's floor arm pins the
        # early direction with gigabyte margins.
        early = got["fp0_mb"] + got["room_at_start_mb"] / 2
        check(foot >= early,
              "free floor: ...and not from the start of the load",
              f"first pressure at footprint {foot:.0f} MB >= {early:.0f} "
              f"(start {got['fp0_mb']:.0f} + half the room "
              f"{got['room_at_start_mb']})")
    ctl, ctl_press = floor_runs["control"]
    check(len(ctl_press) == 0,
          "free floor at 1 MB (the control): no pacing",
          f"{len(ctl_press)} pressure lines, {ctl['held_mb']} MB in "
          f"{ctl['secs']:.2f} s")

    # ---- 8. ...while the fast path is still TAKEN -------------------------
    #
    # Everything above makes the governor look again sooner; none of it may
    # turn the fast path off.  A sample is a few syscalls (~5-10 us) on a
    # dispatch-bound call of 150-300 us, inside the timing noise, so the
    # sample COUNT is what is checked: METALJAX_DEBUG's per-execute stats
    # line carries it (`gov_samples=`), and so does the ingest cadence's
    # line under METALJAX_MEMDBG.  At a 5 s window: program entries take
    # no sample at all, and a load takes one per 256 MB it admits.
    #
    # A churn of same-size puts admits only its first one since the staging
    # pool (runtime/stage_pool.h): each later put reuses the block the last
    # one gave back, which is already resident, and the transfer admits only
    # what is new (metal_client.cc, THE STAGING POOL).  So the per-256 MB
    # count is checked with the pool off (METALJAX_STAGE_POOL_MB=0, the malloc
    # staging this case was written against), and with it on the same churn
    # must take no sample at all.
    streams = {}
    got = run_child(["--entries", "400"], dylib, streams=streams,
                    METALJAX_DEBUG="1", METALJAX_MEM_SAMPLE_US="5000000")
    if got is None:
        return 1
    after = streams["stderr"].split("ENTRIES-BEGIN", 1)[-1]
    per_call = [int(m.group(1)) for m in
                re.finditer(r"gov_samples=(\d+)\(\+new \d+\)", after)]
    got.update(executes=len(per_call), samples=sum(per_call))
    log.append(got)
    check(len(per_call) >= 400 and sum(per_call) <= 1,
          "fast path: 400 program entries inside one window take no sample",
          f"{sum(per_call)} samples over {len(per_call)} executes")
    for pool_mb in ("0", None):
        streams = {}
        extra = {} if pool_mb is None else {"METALJAX_STAGE_POOL_MB": pool_mb}
        got = run_child(["--churn-puts", "16", "4096"], dylib, streams=streams,
                        METALJAX_INGEST_CLEAR_MB="512",
                        METALJAX_MEM_SAMPLE_US="5000000", **extra)
        if got is None:
            return 1
        marks = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(
            r"ingest clear #(\d+): ingested=\d+MB .* gov_samples=(\d+)\(",
            streams["stdout"])]
        got.update(clear_marks=marks, stage_pool_mb=pool_mb)
        log.append(got)
        name = ("fast path: a load takes one sample per 256 MB it admits "
                "(staging pool off)" if pool_mb == "0" else
                "fast path: a same-size churn reuses its staging block and "
                "admits nothing new: no sample")
        if len(marks) >= 2:
            moved = (marks[-1][0] - marks[0][0]) * 512
            took = marks[-1][1] - marks[0][1]
            want = moved // 256
            if pool_mb == "0":
                check(want // 2 <= took <= want + 12, name,
                      f"{took} samples over {moved} MB (expected ~{want})")
            else:
                check(took <= 1, name,
                      f"{took} samples over {moved} MB (a sample per 256 MB "
                      f"would be ~{want})")
        else:
            check(False, name,
                  f"{len(marks)} ingest-clear lines carried gov_samples")

    # ---- 9. ...and no line the machine is NOT near is acted on -----------
    #
    # The other direction of case 7.  What the governor adds to the kernel's
    # counters has to be what they cannot have seen, and nothing else: growth
    # a FRESH answer already holds, counted again, put a process with gigabytes
    # of room over its line -- a 16 MB transfer refused, a program entry
    # stalled ~1 s, a load paced, MLX's pool dumped on the squeeze line
    # (logs/jax0120/ingest/review2-semantics/overcount-sys.log,
    # gov-battery.log; review2-regression/growth.log; every arm below fails
    # on that build, logs/jax0120/ingest/fix2/dev/case9-1.log).  Each child
    # grows by `_REGROW_MB` with no governor reading after it, keeps a line
    # `_REGROW_MARGIN_MB` beyond that, waits for the kernel's answers to hold
    # the growth, and then asks: a tiny program's entry and eight 16 MB
    # transfers, none of which may meet a hard line, a pressure line or a
    # squeeze reclaim, nor take a stall's time.  STALL_MS=0 turns a false hard
    # line into a refusal; the default turns it into a stall (the timing).
    # The squeeze arm starts under the SOFT floor by construction, so its
    # pressure lines, page-cache sweeps and paced transfers are expected;
    # only the squeeze line's reclaim (MLX's pool dumped) is not.
    gov_act = ("hard line", "waiting for memory", "stall cleared",
               "refused", "reclaimed: squeeze")
    for kind, grow, stall in (("sys", "host", "0"), ("sys", "device", "0"),
                              ("sys", "put", "0"), ("sys", "device", None),
                              ("floor", "host", None),
                              ("squeeze", "device", None)):
        extra = {} if stall is None else {"METALJAX_MEM_STALL_MS": stall}
        streams = {}
        got = run_child(["--regrowth", kind, grow, str(_REGROW_MB),
                         str(_REGROW_MARGIN_MB)], dylib, streams=streams,
                        **extra)
        if got is None:
            return 1
        window = streams["stdout"].split("REGROWTH-CHECK", 1)[-1]
        window = window.split("REGROWTH-END", 1)[0]
        acts = [ln for ln in window.splitlines() if "[metaljax-gov]" in ln and
                (any(a in ln for a in gov_act) or
                 (kind != "squeeze" and "pressure:" in ln))]
        # Under the soft floor (the squeeze arm) a program entry sweeps the
        # page cache and a transfer is paced -- both by design -- so only
        # the other arms are timed.
        slowest = (0.0 if kind == "squeeze" else
                   max([got["tiny_ms"]] + got["put_ms"]))
        got.update(stall_ms=stall, gov_actions=len(acts),
                   first_action=acts[0] if acts else None)
        log.append(got)
        what = (f"no double count, {kind} line, {grow} growth"
                f"{'' if stall is None else ', STALL_MS=' + stall}")
        if got.get("setup_error"):
            check(False, f"{what}: the setup left the room it meant to",
                  got["setup_error"])
            continue
        # A floor or squeeze line at or under zero turns the line OFF: then
        # nothing could act, and the check below would pass on nothing.
        line_on = got["line_mb"] > 0 if kind == "floor" else (
            got["line_mb"] // 4 > 0 if kind == "squeeze" else True)
        check(bool(got["aligned"]) and line_on and
              got["room_mb"] >= got["margin_mb"] // 2,
              f"{what}: the setup left the room it meant to",
              f"{got['room_mb']} MB of real room after {got['grew_mb']} MB of "
              f"growth (line {got['line_mb']} MB, free {got['free0_mb']} MB"
              f"{', shrunk to fit' if got['g_mb'] < _REGROW_MB else ''}), "
              f"aligned={got['aligned']}")
        check(not got["refused"] and not acts and slowest <= 50,
              f"{what}: nothing the machine is not near is acted on",
              f"{len(acts)} governor actions"
              f"{' (' + acts[0][:120] + ')' if acts else ''}, slowest call "
              f"{slowest:.1f} ms, {got['held']} of 8 held"
              f"{', ' + got['error'][:80] if got['error'] else ''}")

    # ...and the same with NO quiet after the growth: one 2 GB transfer and
    # then eight 16 MB ones at once, with 1 GB of real room after the big
    # one (`big_then_small`), `_BTS_TRIALS` children per line.  The arms
    # above give the kernel a second and spend its fresh answers before they
    # ask, which is what let a governor that inferred what the kernel's copy
    # had not seen from its own readings pass them while it still ran a
    # false hard-line reclaim -- or, on the floor, a false page-cache sweep
    # -- in about half of all such sequences
    # (logs/jax0120/ingest/review3-semantics/residual2-3e721fd9.log, 8 of 16;
    # residual-floor-3e721fd9.log, 5 of 10; this arm on that build, 10 and 11
    # of 16: logs/jax0120/ingest/fix3/dev/bts2.log).  Here no trial may meet a
    # governor action at all; on the ceiling at STALL_MS=0, where a false
    # hard line can also refuse.  The floor arm's sys ceiling is the
    # default, the sys arm's floor is off (a warm page cache would pace it).
    # The ingest cadence is off: its own page-cache sweep is not a verdict.
    bts_act = gov_act + ("pressure:", "page cache: swept")
    for kind in ("sys", "floor"):
        extra = {"METALJAX_INGEST_CLEAR_MB": "0"}
        if kind == "sys":
            extra.update(METALJAX_MEM_FREE_FLOOR_MB="1",
                         METALJAX_MEM_STALL_MS="0")
        what = (f"no double count, {kind} line, one {_BTS_MB} MB transfer "
                f"then 16 MB ones at once")
        rows, setup = [], None
        for _ in range(_BTS_TRIALS):
            streams = {}
            got = run_child(["--big-then-small", kind, str(_BTS_MB),
                             str(_BTS_MARGIN_MB)], dylib, streams=streams,
                            **extra)
            if got is None:
                return 1
            if got.get("setup_error"):
                setup = got["setup_error"]
                break
            window = streams["stdout"].split("BTS-BEGIN\n", 1)[-1]
            window = window.split("BTS-END\n", 1)[0]
            acts = [ln for ln in window.splitlines() if "[metaljax-gov]" in ln
                    and any(a in ln for a in bts_act)]
            got.update(gov_actions=len(acts),
                       first_action=acts[0] if acts else None)
            rows.append(got)
        log.append({"bts": kind, "trials": rows, "setup_error": setup})
        if setup:
            check(False, f"{what}: the setup left the room it meant to", setup)
            continue
        # The room after everything is in: the margin less the eight small
        # transfers, give or take the machine's motion.  A trial where other
        # memory took that room away (vm_stat says so, whatever the
        # governor thought) is not judged; three in four must be.
        rooms = [r["room_after_mb"] for r in rows]
        judged = [r for r in rows
                  if r["room_after_mb"] >= _BTS_MARGIN_MB // 2 - 128]
        acted = [r for r in judged if r["gov_actions"] or r["refused"]]
        first_puts = sorted(r["put_ms"][0] for r in judged if r["put_ms"]) or [
            float("nan")]
        check(len(judged) >= 3 * _BTS_TRIALS // 4,
              f"{what}: the setup left the room it meant to",
              f"{len(judged)} of {len(rows)} trials kept >= "
              f"{_BTS_MARGIN_MB // 2 - 128} MB of real room after all of it "
              f"({min(rooms)}..{max(rooms)} MB)")
        first = ""
        if acted:
            first = " (" + (acted[0]["first_action"] or
                            acted[0]["error"])[:120] + ")"
        check(not acted,
              f"{what}: no trial meets a governor action",
              f"{len(acted)} of {len(judged)} trials acted{first}; first small "
              f"transfer {first_puts[len(first_puts) // 2]:.1f} ms median, "
              f"{first_puts[-1]:.1f} ms slowest")

    out = os.environ.get("MJ_INGEST_LOG")
    if out:
        pathlib.Path(out).write_text(
            "".join(json.dumps(r) + "\n" for r in log))
        print(f"wrote {out}")
    print(f"\n{failures} failed")
    return failures


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        sys.exit(child(json.loads(sys.argv[2])))
    if len(sys.argv) > 2 and sys.argv[1] == "--checkpoint":
        sys.exit(checkpoint(sys.argv[2]))
    if len(sys.argv) > 2 and sys.argv[1] == "--mapped":
        sys.exit(mapped(sys.argv[2]))
    if len(sys.argv) > 2 and sys.argv[1] == "--oversize":
        sys.exit(oversize(float(sys.argv[2])))
    if len(sys.argv) > 1 and sys.argv[1] == "--baseline":
        sys.exit(baseline())
    if len(sys.argv) > 3 and sys.argv[1] == "--pieces":
        sys.exit(pieces(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:5]))
    if len(sys.argv) > 5 and sys.argv[1] == "--regrowth":
        sys.exit(regrowth(sys.argv[2], sys.argv[3], int(sys.argv[4]),
                          int(sys.argv[5])))
    if len(sys.argv) > 4 and sys.argv[1] == "--big-then-small":
        sys.exit(big_then_small(sys.argv[2], int(sys.argv[3]),
                                int(sys.argv[4])))
    if len(sys.argv) > 5 and sys.argv[1] == "--machine-line":
        sys.exit(machine_line(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]),
                              int(sys.argv[5])))
    if len(sys.argv) > 2 and sys.argv[1] == "--entries":
        sys.exit(entries(int(sys.argv[2])))
    if len(sys.argv) > 3 and sys.argv[1] == "--churn-puts":
        sys.exit(churn_puts(int(sys.argv[2]), int(sys.argv[3])))
    sys.exit(main())
