# Branch `fix-0.32.5/fma-primitive` -- NEW: `mx.fma`, a fusing fma that rounds once

New head: a23ce7cef on v0.32.5 (cfc675e9). Patch: `28-fma-primitive.patch`. One commit; the
commit message is the PR description (repeated below).

## Why (for metaljax)

jax 0.12.1 lowers erfc, exact gelu, erf_inv (so `random.normal`), ndtr, i0e
and polyval through `stablehlo.fma` -- 8 to 27 per call -- where 0.12.0.1
emitted one chlo op.  The jax 0.12.1 port computes each with its own one-op
Metal kernel: exact, but one dispatch and one full-size intermediate per
fma, measured 1.25-3x slower than 0.12.0 on those functions.  `mx::fma`
fuses inside `mx::compile` graphs, so the polynomial becomes one kernel
again with every step single-rounded.  The plugin side (METALJAX_MLX_HAS_FMA,
`LowerFma` -> kFmaMlx) is NOT in this branch: it is switched on when the
port and this SDK are combined.

## What upstream would review

Add mx.fma: a fused multiply-add primitive that rounds once

`mx::fma(a, b, c)` computes `a * b + c` as if with unbounded range and
precision and rounds once to the output type, element-wise with
broadcasting.  It is a new `Fma` primitive, so `mx.compile` fuses it with
the surrounding element-wise ops: a polynomial written with fma becomes
one kernel, as it is with `*` and `+`, but every step keeps the single
rounding that numerical code (Horner evaluation, error-free
transformations, erf / erfinv / ndtr approximations as other frameworks
lower them) depends on.

Semantics
* Float types only: integer and boolean inputs are promoted to float32 like
  the other float-only element-wise ops (`at_least_float`); complex inputs
  raise.  Python scalars are weakly typed against the array operands.
* float32 and float16 round once on every backend.  bfloat16 rounds once on
  the CPU; on the GPU it is the float32 fma rounded to bfloat16 (Metal has
  no bfloat16 fma), i.e. two roundings -- documented in the docstring.
* float64 on the CPU (std::fma).
* vjp (d/da = b * ct, d/db = a * ct, d/dc = ct), jvp, vmap, export.
* Python: scalars AND NumPy arrays are weakly typed against the MLX array
  operands, as in the binary ops (`to_arrays`).
* `MLX_HAS_FMA` is defined next to the declaration in mlx/ops.h, so a C++
  consumer can test for the primitive at compile time.

Metal
* `kernels/ternary_ops.h` gains the `Fma` functor (`metal::fma` in the
  operand type: float, native half -- never through float -- and bfloat16
  via float).  Its name is the primitive's, so the fused kernels of
  `Compiled` spell `Fma()(a, b, c)`, and `is_ternary` (compile.cpp) admits
  it to fusion.
* The standalone path reuses the ternary kernels.  Their first operand was
  hard-wired to `bool` (Select's condition); it is now
  `TernaryFirst<Op, T>::type`, `bool` for Select and `T` for Fma, so
  Select's instantiations and kernel names are unchanged.  The metallib
  instantiates Fma for half, float and bfloat16.  Every JIT-built fused
  kernel's SOURCE text (and so its library hash) now includes the Fma
  functor and the TernaryFirst trait, since ternary_ops() is part of the
  source of every Compiled kernel; the generated code of existing graphs is
  otherwise the same.
* Math mode: the metallib is built with -fno-fast-math, and JIT-built
  libraries (the fused `Compiled` kernels, the JIT ternary kernels) use the
  default `MathMode::Safe` (MTLMathModeSafe).  An explicit `metal::fma`
  rounds once in both, and the tests check it in both, standalone and
  inside `mx.compile`.  Conversely, `a * b + c` inside a fused kernel is NOT
  contracted into an fma in Safe mode (checked: a compiled `a * b + c`
  gives the two-rounding answers), so adding Fma changes no existing
  graph's numerics.
* Metal flushes float32 subnormals: operands, and a result whose EXACT
  value is below 2^-126 (before rounding) is a signed zero; fma follows the
  GPU's float32 rules there and the tests model exactly that.

CPU
* `detail::Fma` (binary_ops.h, so the CPU compiled preamble has it):
  std::fma for float and double.  float16 / bfloat16 are rounded ONCE: the
  product is exact in double, the sum with c is taken exactly by TwoSum,
  rounded to odd to double and then to float, and only then rounded to
  nearest in the 16-bit type (round-to-odd at >= p + 2 bits followed by
  round-to-nearest is correct rounding; Boldo and Melquiond 2005).  A
  float32 fma narrowed to 16 bits would round twice.

CUDA: not implemented.  The standalone op raises NO_GPU there, and
`is_ternary` admits Fma to fusion only on the CPU and when Metal is
available, so a compiled graph on another GPU backend keeps Fma as its own
(NO_GPU) primitive instead of emitting an unknown functor into that
backend's JIT; the tests skip a GPU without an Fma kernel.  A CUDA version
needs `cu::Fma` (__fmaf_rn, __hfma, __hfma for bfloat16) in
device/ternary_ops.cuh and the T-typed first operand in its ternary
kernels.

Tests (python/tests/test_fma.py) against exact rational arithmetic, on the
CPU and the GPU, standalone and inside mx.compile:
* discriminating triples per dtype -- the test first asserts that each one
  separates the single rounding from the two-rounding spellings it names:
  float32 cancellation ((1 + 2^-12)^2 - (1 + 2^-11)), an exact tie plus a
  tail below a double ulp, a product that overflows but whose sum does
  not; float16 the same plus jax's f16_upcast / f16_midpoint triples and a
  midpoint plus a subnormal tail; bfloat16 analogues;
* signed zeros, inf - inf, inf * 0, NaN in each slot; NORMAL operands
  whose product lands mid-subnormal, including an exact half-ulp tie and the
  same tie broken by a small tail; ties to zero;
* one scalar operand in each position (the GPU's sv / vs / general
  kernels) at a length past the work-per-thread threshold;
* random triples near cancellation in all four dtypes;
* a chain of four fmas mixed with add / multiply / maximum compiles to ONE
  Compiled node with no standalone Fma (export_to_dot);
* broadcasting with Python and array scalars, promotion, complex refusal;
* grad, jvp and vmap.
Replacing mx.fma by `a * b + c` fails the triple, random and fusion tests
-- every discriminating triple on every dtype, device and path except two
by construction: GPU bfloat16 "midpoint+tail" (its specified answer is the
float32-fma double rounding) and float16 "jax f16_upcast" (it separates
only the via-float32 spelling).  Replacing it by a float32 fma narrowed to
16 bits fails every float16 and CPU-bfloat16 tie triple.

Not in this patch (what an upstream version still needs): a rebase onto
upstream main, where mlx/compile.cpp was split into mlx/compile/*.cpp
(#4953); the CUDA kernel above; C++ ops / autograd tests; entries in
test_ops.py / test_vmap.py as recent primitive PRs have.

## Built and run (2026-11-30)

* Built in vendor/0.32.5 (SDK r7; 30 merges).  test_fma 7/7 on the fork (gpu, cpu).
* Touched modules (test_fma, test_e8m0_scale, test_config, test_quantized, test_compile, test_ops), fork vs vanilla
  v0.32.5 per test id: 0 that fail on the fork and pass on vanilla (gpu, cpu); test_fma errors on vanilla (no mx.fma).
* Negative controls (round 4, probes/fma/negctl-*.out): `a * b + c` fails every discriminating triple except two by
  construction (GPU bfloat16 "midpoint+tail", float16 "jax f16_upcast"); a float32 fma narrowed to 16 bits fails every
  float16 and CPU-bfloat16 tie triple.
* Independent review (round 4): CPU half-precision fma 0 mismatches against exact arithmetic on 1.2M tie-biased triples
  per type, standalone and compiled; GPU f32 / f16 correct.
* Probe (probes/fma/poly10.py, 10-fma Horner, 4096 x 1024 f32, indicative): compiled fma 2 kernels 0.45 ms; compiled
  a*b+c 3 kernels 0.41 ms (two roundings); 10 standalone fma 11 kernels 0.96 ms.
