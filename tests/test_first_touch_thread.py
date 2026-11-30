"""MLX first touched from a worker thread (MLX v0.32.5's is_main_thread).

From MLX v0.32.5 (#4936) `is_main_thread()` is the PROCESS main thread
(pthread_main_np); in v0.32.4 it was whichever thread called it first, i.e.
the thread that built MLX's scheduler. It decides where a thread's encoders
live: the main thread's in a leaked static map, every other thread's in a
thread_local one that dies with the thread, and only the main thread runs
the CPU stream's error check on enqueue. The plugin's GPU streams are its own
(`new_thread_unsafe_stream`, a global map), but its one CPU-stream use -- the
host-side clamp of a position-specialized loop's dynamic-slice starts
(runtime/control.cc, loop specialization) -- runs on the calling thread's
default CPU stream.

So a child process makes its FIRST metal transfer and its first execute of a
layer-stacked scan that SPECIALIZES (execute_test.py's P49 form: 90 steps
over three per-layer stacks, chunked with K = 4, the generated-kernel path
off, so the body is compiled per chunk with its starts resolved on the CPU
stream) on a worker thread that then exits; the main thread and a second
worker then run the same program.  The narration must show the loop
specialized and specialized replays counted on every thread, every answer
must match the CPU backend's (f32 class) and equal the first thread's bit
for bit.

What the error leg covers, and what it does not: a program that traces in
jax but that the plugin refuses (an f64 multiply, declined at COMPILE) must
surface as a Python exception on a worker thread.  That is a compile-time
refusal raised on the worker; it is NOT an error raised on the CPU stream
during an execute, which is where v0.32.5's main-thread-only CPU-stream
error check would matter.  The plugin's only CPU-stream work is the start
clamp above, and no program that makes it fail is known (none found by
reading control.cc), so that path has no test here.
"""

import os
import subprocess
import sys
import textwrap

CHILD = textwrap.dedent(
    r"""
    import io, threading, sys
    import numpy as np
    import jax, jax.numpy as jnp
    from jax._src.lib import xla_client as xc

    L, B, F = 90, 4, 8

    def rnd(shape, seed):
        return np.asarray(np.random.RandomState(seed).standard_normal(shape),
                          np.float32)

    def scan_over_stacks(h0, ws, bs, xs):
        def step(h, inp):
            w, b, x = inp
            h2 = (jnp.tanh(h @ w * 0.5 + b + x)
                  - jnp.mean(h, axis=0, keepdims=True))
            return h2, (jnp.tanh(h2) @ w, h2 * 2.0)
        carry, ys = jax.lax.scan(step, h0, (ws, bs, xs))
        return carry, ys[0], ys[1]

    args = [rnd((B, F), 900), rnd((L, F, F), 901) * np.float32(0.3),
            rnd((L, 1, F), 902) * np.float32(0.1),
            rnd((L, B, F), 903) * np.float32(0.2)]
    cpu = jax.devices("cpu")[0]
    ref = [np.asarray(v) for v in jax.jit(scan_over_stacks, device=cpu)(*args)]
    metal = jax.devices("metal")[0]

    # An f64 program, lowered here (x64 is a lowering-time switch): it
    # traces fine and the plugin declines it at compile.
    with jax.enable_x64():
        lowered = jax.jit(lambda x: x * x).lower(np.float64(1.5))
        buf = io.BytesIO()
        lowered.compiler_ir().operation.write_bytecode(buf)
        f64_module = buf.getvalue()

    out = {}

    def run(tag):
        try:
            moved = [jax.device_put(a, metal) for a in args]  # first touch
            g = jax.jit(scan_over_stacks)
            for _ in range(2):
                res = [np.asarray(v) for v in g(*moved)]
            out[tag] = res
        except Exception as e:  # noqa
            out[tag] = e

    def bad(tag):
        try:
            exe = metal.client.compile_and_load(f64_module, [metal],
                                                xc.CompileOptions())
            exe.execute([jax.device_put(np.float64(1.5), metal)])
            out[tag] = "no error"
        except Exception as e:  # noqa
            out[tag] = "raised " + type(e).__name__ + ": " + str(e)[:120]

    t = threading.Thread(target=run, args=("first",)); t.start(); t.join()
    run("main")
    t = threading.Thread(target=run, args=("second",)); t.start(); t.join()
    t = threading.Thread(target=bad, args=("bad",)); t.start(); t.join()
    for tag in ("first", "main", "second"):
        v = out[tag]
        if isinstance(v, Exception):
            print(f"{tag} RAISED {type(v).__name__}: {v}"); sys.exit(1)
        # vs jax-CPU at the f32 class of a 90-step recurrence (measured
        # 2.6e-5 absolute), and bit for bit against the first thread's
        # answer: the same program on any thread is the same kernels.
        for got, want, first in zip(v, ref, out["first"]):
            if not np.allclose(got, want, rtol=1e-4, atol=1e-4):
                print(f"{tag} WRONG max {np.max(np.abs(got - want))}"); sys.exit(1)
            if got.tobytes() != first.tobytes():
                print(f"{tag} DIFFERS from the first thread's bits"); sys.exit(1)
    print("bad", out["bad"])
    print("OK", flush=True)
    """
)


def test_mlx_first_touched_on_a_worker_thread():
    import re
    env = dict(os.environ, JAX_PLATFORMS="metal,cpu", METALJAX_DEBUG="1",
               METALJAX_MSL="0", METALJAX_CHUNK_MAX="4")
    proc = subprocess.run([sys.executable, "-c", CHILD], env=env,
                          capture_output=True, text=True, timeout=600)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-6:]
    assert proc.returncode == 0, tail
    assert "OK" in proc.stdout, tail
    assert "bad raised" in proc.stdout and "f64" in proc.stdout, tail
    both = proc.stdout + proc.stderr
    assert re.search(r"loop specialize: trip=90 K=4", both), tail
    spec = [(int(a), int(b)) for a, b in re.findall(
        r"jit_scan_over_stacks: .*?spec=(\d+)/(\d+)", both)]
    # one stats line per execute: 2 executes on each of 3 threads
    assert len(spec) >= 6 and all(s[1] > 0 for s in spec), spec
