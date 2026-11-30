# Branch `fix-0.32.5/compiled-negative-zero-constant` -- NEW: baked constants keep -0.0 and complex parts exactly

New head: 56e5333bd on v0.32.5 (cfc675e9). Patch: `31-compiled-negative-zero-constant.patch`.
One commit; its message is the PR description (below).

## Why (for metaljax)

The plugin bakes rank-0 constants into fused kernels; `x + (-0.0)` at x = -0.0 returned +0.0 (1/that +inf) where
XLA:CPU gives -0.0, through jax, on released 0.12.0 too.  The plugin's literal guard compares in double and lets
-0.0 through; the fix belongs where the literal is printed.

## What upstream would review

compiled: bake negative zeros and complex parts exactly

A size-1 constant of a compiled graph is printed into the generated kernel
source (`print_constant`, mlx/backend/common/compiled.h).  Two cases lost
the value:

* A floating-point -0.0 streams as `-0`, an INTEGER literal; the kernel's
  `static_cast<T>(-0)` (Metal) or `T tmp = -0;` (CPU) is +0.0.  So
  `mx.compile(lambda x: x + mx.array(-0.0))` returned +0.0 for x = -0.0
  (eager: -0.0), on the CPU and the GPU, for float32, float16 and bfloat16.
* Complex constants (`print_complex_constant`) printed each part with
  digits10 + 1 = 7 significant digits (the precision #4511 fixed for real
  constants only), a -0 part as `-0`, and a NaN part as a bare `nan` token,
  which fails to compile ("Unable to build metal library" on the GPU,
  "Failed to compile function" on the CPU).

One helper, `print_float_value`, now prints every floating-point literal:
NaN / +-inf as the NAN / INFINITY macros (as before), a negative zero as
`-0.0` (a floating literal, so its conversion to float, half, bfloat16 or a
complex part keeps the sign on both toolchains), and everything else with
max_digits10 digits of its own type.  `print_float_constant` and both parts
of `print_complex_constant` use it.

Tests (python/tests/test_compiled_constants.py, CPU and GPU):
* a -0.0 constant in `x + c` (x = -0.0), `x * c` (x = 1) and a `where`
  arm, float32 / float16 / bfloat16, checked by sign bit and through
  1 / result = -inf -- fails on v0.32.5;
* real constants that need 9 significant digits (1 + 2^-23, 1 - 2^-24,
  FLT_MAX, 2^-126) bit for bit -- passes on v0.32.5 too (#4511), kept as a
  regression guard;
* complex64 constants (-0 - 0j), (1 + 2^-23) - (1 + 2^-22)j, inf - inf j
  and a NaN real part -- on v0.32.5 the first two lose their sign / digits
  and the NaN one does not compile; inf - inf j already worked.

## Built and run (2026-11-30)

* Branch arm build-b31: test_compiled_constants 3/3 (CPU, GPU).  Vanilla v0.32.5: test_negative_zero_constant and
  test_complex_constant_parts FAIL (CPU first); test_constant_needs_nine_digits passes (fixed by #4511).
* Per case (probes/b31probe.py, out/b31probe-vanilla.out vs -b31.out): vanilla gives +0 for x + (-0.0) in float32 /
  float16 / bfloat16 on CPU and GPU, (+0 + 0j) for the -0 complex constant, (1 - 1j) for the 9-digit complex one, and a
  compile error for a NaN part; inf - inf j works on both.  The branch gives the exact values in every case.
* Through the plugin: tests/test_negative_zero_constant.py (README "Round 8").
