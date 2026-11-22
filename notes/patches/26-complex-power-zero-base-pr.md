# Branch `fix-0.32.4/complex-power-zero-base` — new fork fix (carry-in 2)

**Not a backport: upstream main has the same kernel.** New on v0.32.4; found
by the viewflags round-5 semantics review (`viewflags/review5-semantics/out/
vander0-*.out`, `pow_cells-*.out`).

## Bug

`Power`'s complex64 Metal kernel special-cases a zero base: NaN exponent ->
NaN, every other exponent -> 0, including 0 ** 0. numpy, C's cpow, XLA:CPU
and MLX's real types give 1. Through the plugin: `jnp.vander(z, 4)` on
complex64 with a 0 gives row `[0,0,0,0]` (CPU `[0,0,0,1]`); `z ** 0.0`,
`jnp.power(z, 0.0)` give 0.

## Fix

Inside the zero-base branch only, an exponent equal to 0 (any sign of either
part) returns `{1, 0}`. Free on the hot path. Poles (0 ** -1, 0 ** -0.5,
0 ** 1j) are unchanged (pole class, as decided).

MLX's CPU backend (std::pow) gives NaN for complex 0 ** 0; not changed (the
plugin computes on the GPU). An upstream PR may want to align the CPU too.

## Proposed upstream PR

Title: "metal: complex power of a zero base to a zero exponent is 1". Body:
the commit message.

## Validation

MLX test `test_complex_power_zero_base` (GPU stream, eager and inside
`mx.compile`): vanilla FAIL, fork PASS. Plugin tests against CPU (vander,
`z ** 0.0`, `jnp.power`) belong to the plugin stage.


## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_complex_power_zero_base` | 2xFAIL | 2xok | FAIL | 2xok |
