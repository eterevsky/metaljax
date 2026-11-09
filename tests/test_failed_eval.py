"""An eval that THREW, and the command buffer it left open.

When an MLX eval throws mid-walk -- Metal's live-buffer cap, a kernel whose
Metal library will not build -- what it had already encoded stays in this
thread's OPEN command buffer, and the arrays the throw dropped give their
buffers back.  Once a buffer that command buffer writes is freed (a cache
clear, MLX's own malloc at the cap, or a pack wave's disabled cache, which
frees at once), Metal fails the whole command buffer at execution -- and
whatever the NEXT eval on that stream appended to it fails with it, its
values whatever the fresh buffers held, the error dropped at MLX's next
encoder (plugin-native/runtime/program.h `retire_failed_eval`).  The
recovery rungs retire a failed eval before they free anything (round 2);
these cases pin the boundaries that turn a failed eval into a fallback and
carry on (program.h `retire_after_throw`).

A pack wave whose eval throws is the one with a forced failure here
(METALJAX_PACK_FORCE_FAIL=n, the plugin's test hook: the first n pack builds
throw from a kernel that cannot build, with a real kernel's output already
encoded and dropped -- metal_qmm.cc `MaybeForcePackFailure`).  The matches
fall back to the literal chain and the plain tape runs next, on the same
stream: on the arm without the retire (FIX3 with `retire_after_throw` a
no-op, logs/jax0120/donfollow/mutants/mutant-no-retire-after-throw-*) the
program's first outputs after two failed packs came back wrong, 9 runs of 9
(logs/jax0120/donfollow/p1/pack-multi2.log); now each failed buffer is
committed alone first and the outputs are right.

The same under METALJAX_CONCURRENT_EXECUTE=1 (measurement-only: the
submission lock serializes nothing), where a retire used to commit nothing
and the first outputs came back wrong, 3 runs of 3
(logs/jax0120/donfollow/pr1-semantics/pk.log); every retire commits in
every mode now (plugin-native/metal/retire_concurrent_test.cc pins the
function on its own).

What this pins and what it does not.  The forced failure reaches two retire
sites, `~NoCache`'s and `BuildQmmPacks`' per-match one, and pins them AS A
PAIR: no eval runs between the two, so either one alone isolates the failed
buffer (mutants with one removed pass 4/4 each, with both removed fail 4/4:
logs/jax0120/donfollow/pr1-regression/batchA.log, M2-M4).  The other
`retire_after_throw` boundaries -- the stacked/proj/moe candidates, `Tape`,
the constant fold, LowerModule and LowerModuleFused, the gdn/mla/fmod kernel
probes, a loop's start table, RunOnce's argument and final catches,
MetalBuffer's `Attempted` -- are covered by construction (the same call, at
the catch that turns the failed eval into a fallback or a status), not by a
test that steers a failure into each.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

_PACK = textwrap.dedent("""
    import json
    import numpy as np
    import jax, jax.numpy as jnp
    dev = jax.devices("metal")[0]
    rng = np.random.default_rng(0)
    K, N = 512, 256
    # two quantized-weight dots: a pack wave of two matches
    cs = [rng.integers(-8, 8, size=(K, N)).astype(np.int8) for _ in range(2)]
    ss = [((rng.random(N) + 0.5) * 0.02).astype(np.float32) for _ in range(2)]
    x = (rng.standard_normal((4, K)) * 0.5).astype(np.float32)
    want = sum(x @ (c.astype(np.float32) * s) for c, s in zip(cs, ss))
    f = jax.jit(lambda ws, ss, x: sum(
        x @ (w.astype(jnp.float32) * s) for w, s in zip(ws, ss)))
    args = ([jax.device_put(c, dev) for c in cs],
            [jax.device_put(s, dev) for s in ss], jax.device_put(x, dev))
    res = {}
    for tag in ("first", "second"):   # the call that packs, and the next
        try:
            got = np.asarray(f(*args))
            res[tag] = float(np.abs(got - want).max() / np.abs(want).max())
        except Exception as e:   # noqa
            res[tag] = "raised " + str(e).splitlines()[0][:160]
    h = np.arange(1 << 16, dtype=np.float32)
    res["other"] = bool(np.array_equal(
        np.asarray(jax.jit(lambda t: t * 2 + 1)(jax.device_put(h, dev))),
        h * 2 + 1))
    print("RESULT " + json.dumps(res), flush=True)
""")


def _run(body, env):
    full = dict(os.environ, JAX_PLATFORMS="metal,cpu")
    full.update(env)
    r = subprocess.run([sys.executable, "-c", body], env=full, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=240)
    lines = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    assert r.returncode == 0 and lines, (r.returncode, r.stdout[-3000:])
    return json.loads(lines[-1][len("RESULT "):]), r.stdout


@pytest.mark.parametrize("concurrent", [False, True],
                         ids=["serialized", "concurrent-execute"])
@pytest.mark.parametrize("forced", ["2", "1", None],
                         ids=["both-fail", "one-fails", "control"])
def test_a_pack_wave_whose_eval_threw(forced, concurrent):
    """Both matches' pack evals throw mid-walk (forced), each falls back to
    the literal chain, and the program's outputs -- computed on the same
    stream right after -- are right, as are the next call's.  On the arm
    without the retire the first call's outputs came back wrong (relative
    error 1.0, 9/9 runs; logs/jax0120/donfollow/p1/pack-multi2.log), and so
    did they under METALJAX_CONCURRENT_EXECUTE=1 on the arm whose retire
    skipped that mode (3/3, pr1-semantics/pk.log).  With one match failing
    the other packs; the control packs both."""
    env = {"METALJAX_DEBUG": "1"}
    if concurrent:
        env["METALJAX_CONCURRENT_EXECUTE"] = "1"
    if forced:
        env["METALJAX_PACK_FORCE_FAIL"] = forced
    res, log = _run(_PACK, env)
    falls = log.count("falls back to the literal chain")
    if forced:
        assert falls == int(forced), log[-3000:]
        assert "Unable to build metal library" in log, log[-3000:]
    else:
        assert falls == 0 and log.count("qmm: packed ") == 2, log[-3000:]
    assert isinstance(res["first"], float) and res["first"] < 1e-4, res
    assert isinstance(res["second"], float) and res["second"] < 1e-4, res
    assert res["other"] is True, res
