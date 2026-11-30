"""No census count lost across a jax pin move (review T8; round-2 T1, N2).

`tape_census.py` runs programs that metaljax 0.12.0 fast-pathed on jax
0.12.0.1 -- attention (also GQA decode, through jax.nn.dot_product_attention
and as maxtext's grouped einsum), the norms (jnp, gemma and keras
spellings), an int4 matmul, MoE, msl_scan cells and their gradients (one with
a divide: jax 0.12.1 rewrote the div JVP), a counted loop, constant folding
in a loop body and a 4 KiB captured constant (jax 0.12.1 passes it as an
argument), a scatter-add, a stacked-layer scan, ragged_dot, and
execute_test's own jax-lowered rope-view / projection-pack / stacked-pack
forms -- and counts, per case, the recognizer pseudo-ops and narrations,
msl_scan plans, folds and compiled graphs on the plugin's tape.  A value test
cannot see a lost fast path (the slow paths are exact too); this can.  The
baseline (`data/tape_census_0.12.0.json`) is the released 0.12.0 binary on
jax 0.12.0.1, and moves only in a reviewed commit.

The dynamic-slice START PLAN is counted from its own narration
(`ds_plan_ops` / `ds_plan_axes`, eleven cases; msl_div_grad pinned at jax
0.12.1's value, the baseline's `notes` say why).

What it does NOT cover: the recognizers whose only evidence is hand-written
StableHLO in plugin-native/execute_test.py -- MLA multi-span decode
(`_mla_forms`), the gated delta step (`_gdn_forms`), the maxtext `dot` norm
form and flax's layer norm (this file's
`norm_flax_ln_f32` matches no recognizer on EITHER stack: a spelling of
mine, not flax's own).  The model-level check is the lead's.

`test_polynomial_costs_not_raised`: the polynomials jax 0.12.1 lowers through
stablehlo.fma (erfc, exact gelu, random.normal, polyval; 0.12.0.1 emitted
one chlo op each).  With METALJAX_MLX_HAS_FMA every f32 fma is MLX's fusing
mx::fma and fuses into the compiled graph (the port's own kernel paid one
non-fusing dispatch per fma); their fma and dispatch counts are pinned as
UPPER bounds (`data/tape_census_0.12.1_costs.json`), so falling back to the
kernel path fails -- above FLOORS (every case present, fma = jax's count,
dispatches >= the 0.12.0 stack's or, for erfc, the fused count), so a
narration change that parses to 0 fails instead of passing.
"""
import functools
import json
import os

import tape_census
from helpers import tape_of

HERE = os.path.dirname(os.path.abspath(__file__))


@functools.lru_cache(maxsize=None)
def _now():
    src = open(os.path.join(HERE, "tape_census.py")).read()
    stderr = tape_of(src, debug=True, timeout=600)
    assert "CENSUS-ERROR" not in stderr, [
        l for l in stderr.splitlines() if "CENSUS-ERROR" in l]
    return tape_census.census(stderr)


def test_no_fast_path_lost():
    now = _now()
    base = json.load(open(os.path.join(HERE, "data",
                                       "tape_census_0.12.0.json")))["cases"]
    lost = {(case, f): (n, now.get(case, {}).get(f, 0))
            for case, feats in base.items() for f, n in feats.items()
            if now.get(case, {}).get(f, 0) < n}
    assert not lost, f"fast paths lost (case, feature): (baseline, now) {lost}"


def test_polynomial_costs_not_raised():
    now = _now()
    costs = json.load(open(os.path.join(HERE, "data",
                                        "tape_census_0.12.1_costs.json")))
    missing = [case for case in costs["cases"] if case not in now]
    assert not missing, f"pinned cases missing from the census: {missing}"
    raised = {(case, f): (n, now.get(case, {}).get(f))
              for case, feats in costs["cases"].items()
              for f, n in feats.items()
              if now.get(case, {}).get(f, 0) > n}
    assert not raised, f"costs raised (case, feature): (pinned, now) {raised}"
    # floors (round-3 T5): a changed narration that parses to 0 is a failure
    low = {(case, f): (n, now[case].get(f, 0))
           for case, feats in costs["floors"].items()
           for f, n in feats.items() if now[case].get(f, 0) < n}
    assert not low, f"below the floors (case, feature): (floor, now) {low}"
