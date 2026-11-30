# Branch `fix-0.32.5/config-default-per-call` -- NEW fork fix (lead decision Q1, 2026-11-30)

New head: 25e29f3f3 on v0.32.5 (cfc675e9). Patch: `27-config-default-per-call.patch`.

## Why (read)

v0.32.5's `config::get` (#4647, a5f79fdd; mlx/config.cpp:43-66) stores whatever it returns for an unset variable -- the FIRST caller's default -- in the process-wide map, and every later caller gets that value. Two defaults depend on the call: `MLX_SDPA_PAD_HEAD_DIM` (metal/scaled_dot_product_attention.cpp:473-477, `qL >= 512 && kL >= 512 && !causal && !mask && !sinks`; v0.32.4 read it per call, as the comment there still says) and `MLX_GATED_DELTA_CHUNK` (gated_delta_update.cpp:25, `T > 8 ? (nax ? 16 : 8) : 1`). It also contradicts `mx.config.get`'s documented lookup order. The PJRT plugin reaches the first: its SDPA emit passes no mask for unmasked attention, and its SigLIP 2 so400m row has head dim 72 in both towers (729-token image attention pads by default, 64-token text attention does not), so whichever runs first decided for both.

## Runs

Done: builds standalone; `test_config.TestConfig.test_default_is_per_call` FAILS on vanilla v0.32.5 (gpu and cpu) and passes on vendor/0.32.5. C++ config_tests.cpp case not built (MLX_BUILD_TESTS=OFF).

---

## Draft note (2026-11-29, kept)

# Branch `fix-0.32.5/config-default-per-call` -- NEW fork fix, DRAFT, not merged into vendor/0.32.5

Head 64577d42d, one commit cut from v0.32.5: `mlx/config.cpp` (+27/-11),
`python/tests/test_config.py` (+9), `tests/config_tests.cpp` (+8). NOT BUILT.
Whether it joins the series (as 27, after complex-explicit-vec-conversion) is
the owner's call (README.txt, decisions).

## Why

v0.32.5's `config::get(name, default_val)` (#4647, a5f79fdd; mlx/config.cpp:43-66)
stores whatever it returns for an unset variable -- the FIRST caller's
default -- in the process-wide map, so every later caller gets that value
whatever default it passes. Two MLX defaults depend on the call:

* `MLX_SDPA_PAD_HEAD_DIM` (metal/scaled_dot_product_attention.cpp:473-477):
  `qL >= 512 && kL >= 512 && !causal && !mask && !sinks`. The first
  head-dim 72/80 f16/bf16 attention on a NAX GPU decides padding for the
  process. v0.32.4 read it per call (`env::get_var`, sdpa.cpp:438, "The
  override is read per call", a comment v0.32.5 still carries).
* `MLX_GATED_DELTA_CHUNK` (metal/gated_delta_update.cpp:25): `T > 8 ? (nax ? 16
  : 8) : 1`.

The plugin reaches the first: emits.cc's SDPA emit passes `mask = nullopt`
for unmasked attention, and models.md row 16 (SigLIP 2 so400m/14 @384, bf16;
scripts/model_bench/adapter_keras_extra.py) has head dim 72 (1152 / 16) in
BOTH towers: the image tower's 729-token attention defaults to padding, the
text tower's 64-token one does not. In one forward, whichever runs first
fixes the choice for the other (inferred from the code; which tower the
plugin evaluates first, and whether both are recognized as SDPA, not
checked). A process whose first such call is short or masked and whose later
ones are long and unmasked (or the reverse) would pad differently from
v0.32.4 -- a speed and a ULP difference (NAX kernel on zero-padded lanes vs
the unpadded kernel), and one that depends on call order. It also
contradicts the documented lookup order (`mx.config.get`'s docstring: scoped
update, update, environment, then the default).

## The change

An unset name is remembered in a separate set (so the environment is still
read once per name) and the lookup returns THIS call's default; a set
variable, `update` and `scoped_update` behave as before.

## Tests

`test_config.TestConfig.test_default_is_per_call` and the C++ "test config
default is per call": `get(name, 1) == 1`, then `get(name, 2) == 2`, then
after `update(name, 3)`, `get(name, 4) == 3`. Expected to FAIL on vanilla
v0.32.5 (the second get returns 1) and pass on the branch. Not run.

## Alternative without a fork change

The plugin could export MLX_SDPA_PAD_HEAD_DIM itself (0 or 1) in its static
initializer: deterministic, but no constant reproduces v0.32.4's per-call
default, so one class of calls changes kernel either way.
