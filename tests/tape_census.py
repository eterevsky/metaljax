"""The tape census: programs 0.12.0 fast-pathed, and what the plugin's tape
says about each (run by test_tape_census.py in a child under
METALJAX_DUMP_TAPE=1 METALJAX_DEBUG=1).

Every case prints a marker line to stderr, then runs once on the metal device;
the tape dump and the narration that follow it, up to the next marker, are
that case's.  `census(stderr)` turns that into {case: {feature: count}}.  The
features are the fast paths a jax IR change can silently turn off (the jax
0.12 move lost the ragged_dot one this way, found only by a model benchmark):
the recognizers' pseudo-ops, msl_scan plans, counted-loop detection, constant
folding, the compiled-graph decision.

    python tape_census.py            # run every case (in a child of the test)
"""

import re
import sys

FEATURES = {
    "sdpa": r"metaljax\.sdpa\b",
    "rms_norm": r"metaljax\.rms_norm",
    "layer_norm": r"metaljax\.layer_norm",
    "qmm": r"metaljax\.qmm\b",
    "moe": r"metaljax\.moe\.dot",
    "msl_scan": r"metaljax\.msl_scan",
    "msl_plan": r"msl_scan: compiled plan",
    "while": r"^\[tape\] stablehlo\.while\b",
    "stacked_dot": r"metaljax\.stacked_dot",
    "ragged_dot": r"metaljax\.ragged_dot\b",
    "scatter": r"^\[tape\] stablehlo\.scatter\b",
    # the scatter's combiner method (first attribute: 1 = add)
    "scatter_add": r"^\[tape\] stablehlo\.scatter [0-9,]+ -> \d+ \[1,",
    "fold": r"fold: [1-9][0-9]* const entries",
    "compiled": r"lowered \S+: .*compiled=1",
    # round-2 review N2 / T1: the fma kernel's dispatches (one non-fusing
    # dispatch per stablehlo.fma on the kernel path), and the recognizers
    # that otherwise had only hand-written-module evidence
    "fma": r"^\[tape\] stablehlo\.fma\b",
    "norm_match": r"norm: matched",
    "mla": r"metaljax\.mla_sdpa",
    "gdn": r"metaljax\.gdn_step",
    "kv_update": r"metaljax\.kv_update",
    "rope": r"rope: matched",
    "proj_pack": r"proj: matched a projection pack",
    "stacked_pack": r"stacked: matched a stacked pack",
}

# Numeric features: the sum over the case of the captured number.
# `entries`: tape entries of every executable the case lowers ("lowered X: N
# entries"), the cost the fma kernel adds to (each fma one entry, one
# dispatch).
NUMERIC = {
    "entries": r"lowered \S+: (\d+) entries",
    # the executable's own count of GPU dispatches on its (first) call, from
    # its METALJAX_DEBUG summary line
    "dispatches": r"\] \S+: flushes=.*? dispatches=(\d+) ",
    # the dynamic-slice START PLAN (metal_lowering.cc AppendStartPlan's
    # narration): ops planned, start axes resolved away (round-3 T4)
    "ds_plan_ops": r"ds plan: (\d+) dynamic slice/update op",
    "ds_plan_axes": r"ds plan: \d+ dynamic slice/update op\(s\), (\d+) start axes",
}


def census(stderr):
    out, name, buf = {}, None, []

    def close():
        if name is not None:
            text = "\n".join(buf)
            out[name] = {f: len(re.findall(p, text, re.M))
                         for f, p in FEATURES.items()}
            for f, p in NUMERIC.items():
                out[name][f] = sum(int(n) for n in re.findall(p, text, re.M))

    for line in stderr.splitlines():
        m = re.match(r"=== CENSUS (\S+)", line)
        if m:
            close()
            name, buf = m.group(1), []
        elif name is not None:
            buf.append(line)
    close()
    return out


def _cases():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax

    rng = np.random.default_rng(0)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
    cases = {}

    # attention ([B, H, T, D]) and jax.nn.dot_product_attention
    q, k, v = f32(2, 4, 8, 16), f32(2, 4, 8, 16), f32(2, 4, 8, 16)
    cases["sdpa_bhtd"] = (lambda q, k, v: jax.nn.softmax(
        jnp.einsum("bhqd,bhkd->bhqk", q, k) * 0.25, axis=-1) @ v, (q, k, v))
    qt, kt, vt = f32(2, 8, 4, 16), f32(2, 8, 4, 16), f32(2, 8, 4, 16)
    cases["sdpa_nn"] = (lambda q, k, v: jax.nn.dot_product_attention(
        q, k, v, is_causal=True), (qt, kt, vt))

    # norms
    x, w, b = f32(4, 64), f32(64), f32(64)
    cases["rms_norm"] = (lambda x, w: x * lax.rsqrt(
        jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w, (x, w))

    def ln(x, w, b):
        m = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.maximum(jnp.mean(x * x, axis=-1, keepdims=True) - m * m, 0)
        return (x - m) * lax.rsqrt(var + 1e-5) * w + b
    cases["layer_norm"] = (ln, (x, w, b))

    # int4 weights with a per-channel scale (test_qmm test_jnp_int4_weights)
    codes = rng.integers(-8, 8, size=(128, 64)).astype(np.int8)
    scale = ((rng.random(64) + 0.5) * 0.02).astype(np.float32)
    xq = (rng.standard_normal((2, 128)) * 0.4).astype(np.float32)
    cases["qmm_int4"] = (
        lambda w, s, x_: x_ @ (w.astype(x_.dtype) * s),
        (jnp.asarray(codes, dtype=jnp.int4), scale, xq))

    # MoE (test_moe moe_block), and with an exact-gelu expert (erfc ->
    # a fmuladd polynomial under jax 0.12.1)
    import os
    here = globals().get("__file__")   # unset under `python -c` (tape_of)
    sys.path.insert(0, os.path.dirname(os.path.abspath(here)) if here
                    else os.getcwd())
    import test_moe as M
    wts = M.make_weights(8, 4, 64, 32, seed=7)
    cases["moe"] = (lambda *a: M.moe_block(*a, k=2), tuple(M._args(wts)))

    def gelu_experts(x, wr, br, wgu, bgu, wd, bd):
        s = M.router_scores(x, wr, br, 2)
        gu = jnp.einsum("th,ehm->etm", x, wgu) + bgu[:, None, :]
        y = jnp.einsum("etm,emh->eth",
                       jax.nn.gelu(gu[..., ::2], approximate=False), wd)
        return jnp.sum(y * s.T[..., None], axis=0)
    cases["moe_gelu_exact"] = (gelu_experts, tuple(M._args(wts)))

    # msl_scan: an elementwise RNN cell forward, its gradient, a cell with a
    # divide (jax 0.12.1 rewrote the div JVP) and its gradient
    h0, xs, wm = f32(16, 32), f32(24, 16, 32), f32(32, 32) * 0.1

    def mingru(h0, xs):
        def body(h, x):
            z = jax.nn.sigmoid(x)
            h = (1 - z) * h + z * jnp.tanh(x)
            return h, h
        return lax.scan(body, h0, xs)[1].sum()
    cases["msl_mingru"] = (mingru, (h0, xs))
    cases["msl_mingru_grad"] = (jax.grad(mingru), (h0, xs))

    def divcell(h0, xs):
        def body(h, x):
            n = 1.0 + jnp.abs(x) + h * h
            h = jnp.tanh(x) * h / n
            return h, h
        return lax.scan(body, h0, xs)[1].sum()
    cases["msl_div"] = (divcell, (h0, xs))
    cases["msl_div_grad"] = (jax.grad(divcell), (h0, xs))

    def gru(h0, xs, w):
        def body(h, x):
            h = jnp.tanh(x + h @ w)
            return h, h
        return lax.scan(body, h0, xs)[1].sum()
    cases["msl_rnn_matvec"] = (gru, (h0, xs, wm))
    cases["msl_rnn_matvec_grad"] = (jax.grad(gru, argnums=2), (h0, xs, wm))

    # counted loops: a fori_loop the plugin unrolls / compiles
    cases["fori"] = (lambda h: lax.fori_loop(0, 9, lambda i, h: h * 0.5 + i,
                                             h), (f32(8, 8),))

    # FoldConstants: a scan body that rebuilds an argument-independent table
    # (a 4 KiB iota-derived constant, the row-10 class), and a closed-over
    # 4 KiB constant captured into a loop (jax 0.12.1 passes it as an
    # ARGUMENT now, use_simplified_jaxpr_constants)
    def table_loop(xs):
        def body(c, x):
            t = jnp.sin(jnp.arange(1024, dtype=jnp.float32) * 0.01)
            return c + jnp.sum(t * x), None
        return lax.scan(body, jnp.float32(0), xs)[0]
    cases["fold_table_in_loop"] = (table_loop, (f32(6, 1024),))
    tab = np.sin(np.arange(1024, dtype=np.float32) * 0.01)

    def captured(xs):
        return lax.scan(lambda c, x: (c + jnp.sum(tab * x), None),
                        jnp.float32(0), xs)[0]
    cases["captured_4k_const"] = (captured, (f32(6, 1024),))

    # scatter combiner (add), and a stacked-layer dot (scan over a stack)
    idx = rng.integers(0, 64, 256).astype(np.int32)
    cases["scatter_add"] = (lambda x, i, u: x.at[i].add(u),
                            (f32(64), idx, f32(256)))
    stack = f32(4, 32, 32)

    def layers(x, s):
        return lax.scan(lambda h, w: (jnp.tanh(h @ w), None), x, s)[0]
    cases["stacked_dot"] = (layers, (f32(2, 32), stack))

    # ragged_dot (jax's non-TPU lowering)
    lhs, rhs = f32(16, 32), f32(4, 32, 8)
    gs = np.array([3, 5, 0, 8], np.int32)
    cases["ragged_dot"] = (lax.ragged_dot, (lhs, rhs, gs))

    # --- added in the 0.12.1 port's review round 2 -------------------------
    # The polynomials jax 0.12.1 lowers through stablehlo.fma (0.12.0.1: one
    # chlo op each): their fma count and tape entries (review N2).
    xe = f32(4096)
    cases["poly_erfc"] = (jax.scipy.special.erfc, (xe,))
    cases["poly_gelu_exact"] = (lambda x: jax.nn.gelu(x, approximate=False),
                                (xe,))
    cases["poly_normal"] = (lambda k: jax.random.normal(k, (4096,)),
                            (jax.random.key(0),))
    cs = np.array([0.5, -1.25, 2.0, 0.75, -0.125, 1.5], np.float32)
    cases["poly_polyval"] = (lambda c, x: jnp.polyval(c, x), (cs, xe))

    # Recognizers with jax-LOWERED spellings (review T1).  Decode attention
    # with grouped heads through jax.nn.dot_product_attention (GQA: 8 q
    # heads over 2 kv heads), [B, T, N, H].
    qg = f32(1, 1, 8, 64)
    kg, vg = f32(1, 32, 2, 64), f32(1, 32, 2, 64)
    cases["gqa_decode_nn"] = (lambda q, k, v: jax.nn.dot_product_attention(
        q, k, v), (qg, kg, vg))
    # ...and the same decode spelled as maxtext's grouped einsum
    def gqa_einsum(q, k, v):
        qq = q.reshape(1, 1, 2, 4, 64)
        s = jnp.einsum("btkgd,bskd->bkgts", qq, k) * 0.125
        p = jax.nn.softmax(s.astype(jnp.float32), axis=-1)
        o = jnp.einsum("bkgts,bskd->btkgd", p, v)
        return o.reshape(1, 1, 8, 64)
    cases["gqa_decode_einsum"] = (gqa_einsum, (qg, kg, vg))

    # Norm spellings: gemma's (1 + w) in f32 around a bf16 activation,
    # keras' power(-0.5) with a downcast, flax's layer norm with bias.
    xb = jnp.asarray(f32(1, 4, 256), jnp.bfloat16)
    wn = (1.0 + 0.05 * f32(256)).astype(np.float32)
    bn = f32(256) * 0.1

    def gemma_rms(x, w):
        xf = x.astype(jnp.float32)
        v = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
        return (xf * lax.rsqrt(v + 1e-6) * (1.0 + w)).astype(x.dtype)
    cases["norm_gemma_bf16"] = (gemma_rms, (xb, wn))

    def keras_rms(x, w):
        xf = x.astype(jnp.float32)
        v = jnp.mean(jnp.power(xf, 2), axis=-1, keepdims=True)
        y = xf * jnp.power(v + 1e-6, -0.5)
        return (y * w).astype(x.dtype)
    cases["norm_keras_bf16"] = (keras_rms, (xb, wn))

    def flax_ln(x, w, b):
        m = jnp.mean(x, axis=-1, keepdims=True)
        v = jnp.mean(jnp.square(x - m), axis=-1, keepdims=True)
        return (x - m) * lax.rsqrt(v + 1e-6) * w + b
    cases["norm_flax_ln_f32"] = (flax_ln, (f32(1, 4, 256), wn, bn))

    # execute_test's own jax-lowered forms (rope view in a scan over steps,
    # the sibling projection pack, the sibling stacked pack): the census
    # holds their counts against the 0.12.0 stack too.
    sys.path.insert(0, os.path.join(
        os.path.dirname(sys.path[0]), "plugin-native"))
    import execute_test as E
    cases["rope_scan_bf16"] = (
        E._rope_scan("rope_scan_bf16", E._rope_keras, jnp.bfloat16),
        tuple(E._rope_args(41, steps=4)))
    for label, fn, make_args, _calls in E._proj_pack_forms():
        if label.startswith("F2"):
            cases["proj_pack_F2"] = (fn, tuple(make_args(1000)))
    for label, fn, args in E._stacked_pack_forms():
        if label.startswith("S1"):
            cases["stacked_pack_S1"] = (fn, tuple(args))
    return cases


def main():
    import jax
    import numpy as np

    dev = jax.devices("metal")[0]
    for name, (f, args) in _cases().items():
        print(f"=== CENSUS {name}", file=sys.stderr, flush=True)
        try:
            with jax.default_device(dev):
                for leaf in jax.tree.leaves(jax.jit(f)(*args)):
                    np.asarray(leaf)
        except Exception as e:  # noqa: BLE001 - recorded, not fatal
            print(f"CENSUS-ERROR {name}: {type(e).__name__}: {str(e)[:300]}",
                  file=sys.stderr, flush=True)
    print("=== CENSUS __end__", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
