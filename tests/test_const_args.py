"""Closed-over arrays over 1 KiB are executable ARGUMENTS since jax 0.12.1.

jax 0.12.1 turned on `jax_use_simplified_jaxpr_constants` and raised
`jax_embedded_constants_max_bytes` from 32 to 1024 (config.py; 0.12.0.1 had
False / 32): a non-scalar closed-over numpy array of more than 1 KiB reaches
the plugin as `%argN {jax.const = true}`, not a constant in the module.  On
jit's C++ fast path jax transfers it once and keeps the device buffer; on a
call that refuses the fast path -- any effect, ordered or not
(jax.debug.print(ordered=True), io_callback), RefEffects -- jax's Python path
re-shards it on EVERY call (pjit.py `_pjit_call_impl_python` ->
`shard_const_args`), a host-to-device copy each time (round-2 review S2;
CPU-side probe: 100 MB on each of 3 calls).  JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS
=False restores 0.12.0's embedding.

Counted through the plugin's own ingest narration (METALJAX_DEBUG: one
"ingest <type> <bytes> bytes" line per host transfer, the first 16 of each
copy shape), for a 64 KiB weight over 3 calls.  The numbers pin jax's
behaviour as the plugin sees it; a change on either side shows here.
"""
import os
import re
import subprocess
import sys

import pytest

_CHILD = r"""
import sys
import jax, jax.numpy as jnp, numpy as np
W = np.random.default_rng(0).standard_normal((64, 256)).astype(np.float32)
mode = sys.argv[1]
def plain(x):
    return x @ W
def effect(x):
    jax.debug.print("{}", x[0, 0], ordered=True)
    return x @ W
f = jax.jit(plain if mode == "plain" else effect)
with jax.default_device(jax.devices("metal")[0]):
    for i in range(3):
        sys.stderr.write(f"=== CALL {i}\n"); sys.stderr.flush()
        x = np.full((4, 64), float(i), np.float32)
        np.asarray(f(x))
"""

_WEIGHT = 64 * 256 * 4


def _transfers(mode, simplified=True):
    env = dict(os.environ, METALJAX_DEBUG="1")
    if not simplified:
        env["JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS"] = "False"
    r = subprocess.run([sys.executable, "-c", _CHILD, mode], env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    calls = r.stderr.split("=== CALL ")[1:]
    assert len(calls) == 3, r.stderr[-3000:]
    pat = rf"\] ingest F32 {_WEIGHT} bytes"
    return [len(re.findall(pat, c)) for c in calls]


@pytest.mark.parametrize("mode,simplified,want", [
    ("plain", True, [1, 0, 0]),      # the fast path keeps the device buffer
    ("effect", True, [1, 1, 1]),     # an effect: re-sent on every call
    ("effect", False, [0, 0, 0]),    # embedded (0.12.0's behaviour)
])
def test_closed_over_weight_transfers_per_call(mode, simplified, want):
    assert _transfers(mode, simplified) == want
