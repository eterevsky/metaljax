# Notes for the owner: MX quantizer NaN on all-zero blocks (jax 0.12.1, CPU)

Working notes, not issue or PR text. jax's contribution policy asks that
contributors not use AI to speak for them, so the issue and PR wording should
be your own. Everything below was run on this machine (M5 Max, CPU backend
only, `JAX_PLATFORMS=cpu`, no Metal plugin loaded) unless it says "read".

Branch: `metaljax/mx-quantize-zero-block` in
`~/.cache/metaljax-bench/upstream/jax-patches`, one commit `2a01c69` on
upstream main `0321d61`. Patch: `02-mx-quantize-zero-block.patch` (this
directory).

The commit carries this machine's default git identity. Before it is sent,
re-create it with the author e-mail the Google CLA is signed with, as was
done for patch 01 (jax-ml/jax#42991).

Status: prepared 2026-11-30, NOT sent. Oleg sends upstream material
himself, one patch at a time, and writes the issue or PR text in his own
words.

## What is wrong

`jax.nn.scaled_dot_general` with the `'mxfp8'` config returns NaN on CPU in
jax 0.12.1 (and on main) when an operand has an all-zero 32-element block,
for example a dead ReLU block or a zero-padded weight. 0.12.0.1 returned
finite values.

The cause is in `quantize` (`jax/_src/cudnn/scaled_matmul_stablehlo.py`). It
divides every block by its E8M0 scale. An all-zero block gets scale code 0,
which is 2**-127, the smallest E8M0 value. 2**-127 is a float32 subnormal
(float32's smallest normal is 2**-126; `e8m0_finfo.txt`). XLA:CPU runs
executables with denormals flushed to zero, so the run-time division is a
division by zero:

- mxfp8, all-zero block: 0/0 = NaN for all 32 elements. e4m3fn has a NaN, so
  NaN is stored and propagates through the dot.
- mxfp4, all-zero block: e2m1fn has no NaN. The NaN converts to -0, so
  outputs stay finite and the stored elements are -0 instead of +0.
- Blocks whose maximum is not zero but at most about `max * 2**-127` (tiny
  blocks: below about 2**-118 for mxfp8, 2**-124 for mxfp4) also get code 0.
  Their non-zero elements become x/0 = +-inf, clipped to +-max (448 for
  e4m3), and their zero elements become NaN. This is silent saturation, not
  only NaN.

## Reproduction

`repro.py`, one short script with no project code. Outputs:
`repro-jax-0.12.0.1.txt`, `repro-jax-0.12.1.txt`,
`repro-jax-main-0321d61-jaxlib-0.12.1.txt` (main, unpatched),
`repro-jax-main-0321d61-patched-jaxlib-0.12.1.txt` (main plus the fix).

| case | 0.12.0.1 | 0.12.1 | main 0321d61 | main + fix |
|---|---|---|---|---|
| mxfp8 quantize, all-zero block | 0 NaN | 32/32 NaN | 32/32 NaN | 0 NaN (+0) |
| mxfp8 quantize, block with one zero element | 0 | 0 | 0 | 0 |
| mxfp8 quantize, tiny block (max 2**-120) | 27 distinct values | all +-448 | all +-448 | 27 distinct values |
| mxfp8 scaled_dot_general, one zero block in lhs | 0/128 NaN | 16/128 NaN | 16/128 NaN | 0 |
| mxfp8 sdg, plus one zero block in rhs | 0/128 | 23/128 NaN | 23/128 NaN | 0 |
| mxfp4 quantize, all-zero block | +0 | -0 (bits 0x80000000 after f32 cast) | -0 | +0 |
| mxfp4 sdg, either case | 0 NaN | 0 NaN | 0 NaN | 0 NaN |

This matches the reviewers' numbers: 32/32 NaN for the zero block, and 23 of
128 for their probe, which zeroes a block in both operands (16 outputs in row
2 plus 8 in column 5, minus the one they share). With a zero block in one
operand only, the count is 16.

How the scripts were run: 0.12.1 with `venvs/jax0121/bin/python -B`; 0.12.0.1
with `metaljax/.venv/bin/python -B -S` and `PYTHONPATH=<its site-packages>`.
`-S` skips the `.pth` that puts metaljax's `src/` (the Metal plugin loader) on
the path, and the outputs print `metal plugin imported: False`. Main ran from
the jax-patches clone by `PYTHONPATH`, on jaxlib 0.12.1 with the ml_dtypes
0.7.0 overlay (main needs ml_dtypes >= 0.7; the venv has 0.6.0), the same
setup as patch 01.

## Since when and why (with source pointers)

### jax: unchanged; the quantizer is the same in all three trees

`quantize` and its helpers are textually the same in 0.12.0.1, 0.12.1 and
main (`diff` of the file: between 0.12.0.1 and 0.12.1 only the
`_scaled_matmul_remat` rule was added; 0.12.1 and main are identical).

| | 0.12.0.1 | 0.12.1 and main 0321d61 |
|---|---|---|
| `cast_to_e8m0_with_rounding_up` (amax/max -> code; a zero ratio gives code 0) | 579 | 626 |
| `e8m0_to_dtype`, `near_zero_value = ... 2**-127` | 592, 596 | 639, 643 |
| `where(new_x == 0, near_zero_value, new_x)` (the guard) | 597-599 | 644-646 |
| `def quantize` | 602 | 649 |
| `scaled_x = x.astype(np.float32) / e8m0_to_dtype(scales_q, np.float32)` (the divide) | 624 | 671 |

The guard replaces the scale value 0.0 (code 0 shifted into float32's
exponent field) with 2**-127, which is the value code 0 encodes in E8M0. So
the arithmetic is right in IEEE terms. numpy, without flushing, gives
x / 2**-127 = x * 2**127 (0 for 0; `divide_probe-*.txt`, first line). That is
what the author evidently intended: zero blocks to quantize to zeros, tiny
blocks to be scaled up by 2**127.

The StableHLO is identical between releases. `lower_ir.py` prints the lowered
module of the mxfp8 quantizer and of a whole `scaled_dot_general` under both
releases (`stablehlo-{quantize,sdg}-jax-{0.12.0.1,0.12.1}.mlir`). `diff`
finds no difference in either. The guard constant appears as
`stablehlo.constant dense<5.87747175E-39>` and the divide as
`stablehlo.divide %0, %34 : tensor<1x8x2x32xf32>`. The change is entirely on
the XLA side.

### XLA: the divide-by-broadcast rewrite now needs fast math on CPU

`xla/hlo/transforms/simplifiers/algebraic_simplifier.cc`, `HandleDivide`:

- xla-d8679698 (jax 0.12.0.1): `HandleDivide` at line 2506; the rule
  `// A / broadcast(B) => A * broadcast(1 / B)` at 2632, with the condition at
  2639-2642: `executing_on_cpu() && enable_sink_broadcast() && (!IsComplexType(...) || enable_fast_math())`.
  Real types always qualified.
- xla-97b8433b (jax 0.12.1): `HandleDivide` at 2592; the same rule at 2718,
  whose new comment (2722-2725) says the rewrite "introduces an intermediate
  rounded reciprocal" and is applied only with fast math. Condition at
  2727-2730: `executing_on_cpu() && enable_sink_broadcast() && enable_fast_math() && Match(...)`.
- The option behind it: `xla/service/cpu/cpu_compiler.cc` sets
  `executing_on_cpu(true)` and
  `set_enable_fast_math(debug_options.xla_cpu_enable_fast_math())`
  (97b8433b: 372-374; d8679698: 511-513). `xla_cpu_enable_fast_math`
  defaults to false (`xla/debug_options_flags.cc`, 97b8433b:278,
  d8679698:288), and jax does not set it.
- Flushing: `xla/pjrt/cpu/cpu_client.cc` wraps execution in
  `tsl::port::ScopedFlushDenormal` (97b8433b:1651, d8679698:1595; also
  `xla/service/cpu/cpu_executable.cc:470` in both).
- The XLA checkouts here are shallow (one commit each), so the XLA commit
  that changed the rule was not identified. It lies between d8679698
  (2026-10-15) and 97b8433b (2026-11-17). The comment carries
  `TODO: b/504985408`.

### How 0.12.0.1 stayed finite: compile-time folding, not finite run-time math

The reviewers' account is right in substance. One detail is refined: the
fold happened in LLVM, after XLA's rewrite had exposed it, not in XLA's HLO
simplifier.

- Optimized HLO on 0.12.0.1 (`divide_probe-jax-0.12.0.1.txt`, last lines, and
  `compiled_hlo-quantize.txt`): the big divide became
  `multiply(x, broadcast(divide(1, select(eq, 2**-127, s))))`. A run-time
  `divide(1, select(...))` remains in the HLO.
- LLVM IR (`dump-0.12.0.1/*select_divide*ir-with-opt.ll`, made with
  `dump_ir.py` and `--xla_dump_emitter_re=.*`):
  `%9 = select i1 %7, float f0x7F000000, float %8` where `%8 = fdiv 1.0, %6`.
  LLVM folded `1 / select(p, 2**-127, s)` into `select(p, 2**127, 1 / s)`,
  computing 1/2**-127 = 2**127 at compile time with IEEE semantics (the
  functions carry no `denormal-fp-math` attribute). The likely pass is
  InstCombine's fold of a binop into a select with a constant arm; that is
  inferred from the IR, not traced.
- On 0.12.1 (`dump-0.12.1/...broadcast_divide...ir-with-opt.ll`):
  `select i1 %13, float f0x00400000, float %12` (the subnormal 2**-127)
  followed by `fdiv float %x, %14` per element, so the subnormal reaches the
  run-time divide.
- Direct demonstration (`divide_probe.py`, identical results on both
  releases): with the divisor 2**-127 as a run-time argument,
  `jit(x / d)` gives NaN for x = 0 and inf for every non-zero x, including
  2**-120, whose IEEE quotient is 128. `jit(1 / d)` gives inf, and
  `jit(d * 2)` gives 0 (IEEE: 2**-126, normal), so the input is flushed.
  `x / 2**-127` with a compile-time constant divisor is finite on both. So
  0.12.0.1 was finite only because the reciprocal was folded at compile time.
  Any run-time divide by 2**-127 on XLA:CPU is a divide by zero, before and
  after.
- Side observation (the reviewers' `subnormal_div.txt`): the removed rewrite
  also changes bits for ordinary divides by broadcast normal values
  (`x / broadcast(y)`: different hashes between releases). That is XLA's
  intent (exact division instead of reciprocal-multiply) and is unrelated to
  this patch. For the quantizer's normal blocks the divisor is a power of
  two, so both forms are exact and the bits did not change (see below).

## Upstream main

Affected; this was run, not only read. Main's `scaled_matmul_stablehlo.py` is
identical to 0.12.1's. The reproducer on main 0321d61 with jaxlib 0.12.1
gives the same numbers as 0.12.1 (table above). Caveat: this is main's jax
Python on jaxlib 0.12.1, so on XLA 97b8433b. Main pins XLA 25f63e49, which is
not available here, so that combination was not run. If XLA reverted or
reshaped the rule after 97b8433b, a jaxlib built from main could behave
differently.

## Other backends (read only, nothing run)

- Every backend uses the same quantizer. `jax.nn.scaled_dot_general` calls
  `cudnn_scaled_dot_general`, which goes through `scaled_dot_impl` and then
  `quantize` (jax-side HLO) for both operands, and for the gradient operands
  in the custom VJP. Only the matmul differs between backends: a cuDNN
  block-scaled custom call on CUDA (`_scaled_matmul_gpu_lowering`), a ROCm
  lowering, and on CPU a dequantize-and-dot (`_scaled_matmul_cpu_lowering_impl`).
- XLA:GPU does not flush f32 subnormals by default. `xla_gpu_ftz` is a proto
  bool with no default set (false; `xla/xla.proto:1248`, flag in
  `debug_options_flags.cc`). Only when it is true do `nvptx_backend.cc:135-145`
  and `amdgpu_backend.cc:624-627` add preserve-sign denormal attributes. So on
  GPUs with default flags the division by 2**-127 should be the exact IEEE
  one, and the guard works as the author intended. The divide-by-broadcast
  rewrite is CPU-only (`executing_on_cpu()`), so its removal does not touch
  GPU. Not verified on hardware. Anyone running with `--xla_gpu_ftz=true`
  would presumably see the CPU behavior.
- `e8m0_to_dtype` also has an f16 branch whose guard, 2**-15, is an f16
  subnormal (f16's smallest normal is 2**-14). Its only caller passes
  float32, so that branch is dead today. The patch does not touch it.

## The candidate fix

In the mxfp8/mxfp4 branch of `quantize`:

```python
is_min_scale = scales_q == 0
x = x.astype(np.float32)
scaled_x = jnp.where(
    is_min_scale,
    x * np.float32(2**127),
    x / e8m0_to_dtype(jnp.where(is_min_scale, 1, scales_q), np.float32),
)
```

Blocks with scale code 0 are multiplied by 2**127, a normal float32. This is
exact and equals the IEEE x / 2**-127. All other blocks are divided by their
scale exactly as before; the inner `where` just keeps the subnormal out of
the discarded branch's divisor. Scale codes are unchanged (a zero block still
carries code 0 = 2**-127). The patch also adds a 4-line CHANGELOG entry under
"Bug fixes" and a test.

What it deliberately does not do:

- It does not change `cast_to_e8m0_with_rounding_up` or `e8m0_to_dtype`, or
  which code a block gets.
- It does not touch nvfp4 (its divisor is an e4m3 scale clipped at >= 0; not
  examined beyond that).
- It does not touch the CPU dequantize in `_scaled_matmul_cpu_lowering_impl`.
  That multiplies by the e8m0 scale, so code-0 blocks dequantize as
  q * 2**-127, which XLA:CPU flushes to 0. For zero blocks this is correct.
  For tiny blocks the true products are subnormal or near-subnormal anyway.
- It does not fix two pre-existing quirks it does not need to:
  - A block containing NaN gets scale code 0, not 0xFF: the NaN ratio's
    exponent rounds up to 0x100 and wraps in `astype(uint8)`.
  - A block containing inf gets code 255 (E8M0 NaN), and its finite elements
    quantize to 0.

  The fix keeps both behaviors as they were. A NaN element still quantizes to
  NaN in mxfp8.

### Options compared (`compare_options.py`, outputs `compare_options-jax-{0.12.0.1,0.12.1}.txt`)

Each option is `quantize`'s MX branch with one change:

| option | what it does | normal blocks (quantized values, codes, sdg fwd and grads) | zero block | tiny blocks | NaN block | codes |
|---|---|---|---|---|---|---|
| **C** (chosen): `where(code==0, x*2**127, x / scale(where(code==0, 1, code)))` | multiply the min-scale blocks | bit-equal to unpatched | +0 = IEEE | = IEEE (with subnormal inputs flushed) | NaN kept | unchanged |
| C2: divide by the normal 2**-126 for code 0, then `where(code==0, q*2, q)` | normal guard plus exact fix-up | bit-equal | = IEEE | = IEEE (inputs flushed) | kept | unchanged |
| B: `x * bitcast((254 - min(code,254)) << 23)` | reciprocal from exponent arithmetic, no divide at all | bit-equal (power-of-two multiply and divide give the same rounded value) | = IEEE | = IEEE (inputs flushed) | kept | unchanged |
| D: `where(code==0, 0, x / scale(where(code==0,1,code)))` | select the quotient | bit-equal | = IEEE | zeroed (differs from IEEE and from 0.12.0.1) | **NaN hidden** (NaN blocks have code 0 and become all zeros) | unchanged |
| A: `scales_q = maximum(scales_q, 1)` | normal minimum scale | bit-equal | = IEEE values | lose one bit (differs) | kept | **0 -> 1 for zero, tiny and NaN blocks** |

C, C2 and B behave the same on everything tested. C was chosen because it
leaves the existing divide in place for every other block, so the non-zero
path is the same HLO apart from a select. B is a single multiply and arguably
neater, but it changes the divide for all blocks and needs the
`min(code, 254)` clamp to reproduce the old results for inf blocks (code 255).
That is easy to get subtly wrong, and only an equivalence argument shows it
right. D silently turns NaN inputs into zeros, and A changes the scale codes
the format stores.

"Tiny blocks = IEEE (inputs flushed)" means: equal to a numpy IEEE reference
of the same algorithm after flushing subnormal input elements to zero. Some
elements of a block whose maximum is 2**-120 or 2**-125 are float32
subnormals, which XLA:CPU flushes on input whatever the patch does. Unpatched
0.12.0.1 gives the same.

### Bit-equality evidence for normal blocks

- `compare_options.py`, run under jax 0.12.1 and under jax 0.12.0.1 (CPU),
  covers mxfp8 and mxfp4, inputs f32, bf16 and f16 at magnitudes 1e-30..1e30,
  shape (4, 64, 256). All options are bit-equal to the unpatched `quantize`,
  both quantized values and scale codes. `scaled_dot_general` forward plus
  `value_and_grad` (both operand gradients) on random inputs is bit-equal too.
  The orig digests are identical between the two releases.
- `digests.py` runs the real patched function from the branch, not a copy,
  with mxfp8 and mxfp4, f32/bf16/f16 inputs at 1e-20..1e3, shape
  (8, 128, 512), plus sdg forward and gradients for f32 and bf16. It ran
  against four jax sources (`digests-*.txt`):
  - main patched equals jax 0.12.0.1 on every line.
  - main unpatched equals jax 0.12.1 on every line.
  - Patched and unpatched differ only on the f16 x 1e-20 lines. 1e-20
    underflows to 0 in float16, so those inputs are all-zero, the bug case
    itself, and not normal blocks (mislabeled in the script).
- Not run: main's jax source on jaxlib 0.12.0.1. Option C under 0.12.0.1 was
  checked as a copy in `compare_options.py`.

### The test

`tests/nn_test.py::NNFunctionsTest::testMxQuantizeMinimumScale`, placed after
the existing `testMxQuantize` and parameterized the same way (mode mxfp8 or
mxfp4, dtype bf16 or f32). It runs on CPU and GPU (CUDA gated at compute
capability 10.0 like `testScaledMatmul`; the existing `testMxQuantize` is
GPU-only, which is why it never saw this). It checks:

1. An all-zero block and a block holding `max * 2**-127` and
   `-max * 2**-128` both get scale code 0 and quantize exactly to
   `[0...]` and `[max, -max/2, 0...]`.
2. `scaled_dot_general` with an all-zero block in each operand is finite.

Runs (`run_tests.sh`; logs and junit XML in `runs/`, each log's first line
records the branch, HEAD and whether the source fix was applied):

| run | unpatched main 0321d61 | with the fix |
|---|---|---|
| `nn_test.py -k "Scaled or MxQuantize"`, x64 off | 4 failed, 37 passed, 18 skipped | 41 passed, 18 skipped |
| same, `JAX_ENABLE_X64=1` | 4 failed, 37 passed, 18 skipped | 41 passed, 18 skipped |
| all of `tests/nn_test.py`, x64 off | 4 failed, 214 passed, 30 skipped | 218 passed, 30 skipped |
| `tests/scaled_matmul_stablehlo_test.py`, x64 off | 2 passed, 81 skipped | 2 passed, 81 skipped |
| `-k "Scaled or MxQuantize"` on the commit itself (2a01c69) | | 41 passed, 18 skipped |

The 4 failures are exactly the new test's 4 cases:

- mxfp8: NaN where 0 is expected.
- mxfp4: -3 expected, -6 found (the saturated tiny element). The all-zero
  block's -0 passes `assertArraysEqual`, so mxfp4 fails only on the tiny
  block.

Every other test's outcome is the same with and without the fix (junit
diff). Most scaled-matmul tests in both files are GPU-only and skip here.

`ruff check` 0.16.1 (the version pinned in `.pre-commit-config.yaml`) passes
on both changed Python files. Full pre-commit (pyrefly) was not run.

## Not verified

- GPU (CUDA, ROCm): nothing run. The claim that GPUs do not flush comes from
  reading XLA flag defaults. The new test was not run on GPU. On CUDA it
  needs compute capability 10.0 or newer, and on ROCm it runs and calls the
  mxfp8/mxfp4 lowering there.
- jaxlib built at main's XLA pin (25f63e49).
- The exact LLVM pass that folded the reciprocal in 0.12.0.1 (inferred from
  the optimized IR).
- The XLA commit that gated the rewrite on fast math (shallow checkouts).
- The OCP MX specification text itself (no network). The claim that a zero
  block's code is 0 = 2**-127 rests on jax's own code:
  `cast_to_e8m0_with_rounding_up` deliberately does not round ratios at or
  below 2**-127 up (the `exp == 0 and mant <= 0x400000` clause), and on
  ml_dtypes' `float8_e8m0fnu` (code 0 = 5.877e-39 = 2**-127 = its min and
  smallest_normal; code 255 = NaN).
- x86 CPUs: only Apple-silicon CPU runs. XLA's flush scope is
  platform-independent code (`ScopedFlushDenormal` sets FTZ/DAZ on x86 and
  FZ on ARM), so the same result is expected there, but it was not run.

## Questions a maintainer may ask

1. Should XLA's simplifier change be revisited instead? Arguably no. The
   rewrite was gated because it rounds an intermediate reciprocal. Here it
   only hid a run-time division by a subnormal through a compile-time fold.
   Any code that divides by a run-time subnormal on XLA:CPU has this problem,
   and jax's own `tests/api_test.py` (around line 8424, added in c62e429)
   already notes that e8m0's 2**-127 "is a float32 denormal that XLA may
   flush". It may still be worth telling XLA that the fast-math gating
   changed observable results for this pattern.
2. Is the GPU path affected? Not with default flags, by reading (see above).
   The fix is harmless there: the same values, a multiply by a normal
   constant in place of a divide by 2**-127.
3. Why not store scale code 1 for zero blocks? Possible: zeros don't care
   about the scale. But it changes the stored codes and costs tiny blocks a
   bit of precision, and the code clearly intends code 0 for them.
4. Why not avoid the divide entirely (option B)? Also fine and bit-equal in
   testing, but it needs the clamp for inf blocks (code 255), and it rewrites
   the path every normal block takes.
5. mxfp4: the all-zero block was finite but stored -0. With the fix it is +0
   again, as on 0.12.0.1.
6. Should the NaN-block scale code (0 instead of 0xFF) be fixed too? It is a
   separate pre-existing issue. The fix keeps the NaN in the elements, so it
   still propagates.
