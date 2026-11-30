# Branch `fix-0.32.5/complex-explicit-vec-conversion` -- carried clean

Old: `fix-0.32.4/complex-explicit-vec-conversion` (patch 32, head ba9703ced). New head: 503f11d58 on v0.32.5 (cfc675e9). Patch: `26-complex-explicit-vec-conversion.patch`.

## Port to v0.32.5

Same diff.

## Does it still do what it says? (read off the v0.32.5 code)

complex.h unchanged v0.32.4..main. v0.32.5's new or changed kernels that are instantiated for complex64 (gemv_t's new tiles, #4769's gemv/steel axpby changes) use only `static_cast<AccT>(float)` and complex arithmetic, which stay allowed; the new quantized/SDPA kernels are not instantiated for complex. A runtime-compiled source that leaned on the deleted implicit conversions would fail only when built, so only the metallib build and the JIT tests prove it.

## Planned check (written before the build)

Build the metallib (AOT kernels) + test_custom_kernel_complex_vector_conversion + the MLX suite's complex tests (JIT kernels); the plugin's complex tests.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok (metallib 224.8 MB, 0 warnings); test_custom_kernel_complex_vector_conversion 5 subtests FAIL on vanilla gpu+cpu, ok on fork

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/complex-explicit-vec-conversion` — NEW fork fix (slow runtime Metal compiles)

Head ba9703ced (round 2; round 1 was 767cc59e6, kept as
backup-r7/complex-explicit-vec-conversion), one commit cut from v0.32.4:
`mlx/backend/metal/kernels/complex.h` (+69/-10) and tests in
`python/tests/test_fast.py` (+96), `test_compile.py` (+77), `test_array.py`
(+76), `test_fft.py` (+36). Not in upstream: complex.h on upstream main
fc344c986 (2026-11-06, the newest fetched) still has the implicit operators.
They came with #3981 (a88d454d), first released in v0.32.1; v0.32.0 does not
have them.

Round 2 (after review) added the deleted operators between `complex_t` and
vectors (item 3 below), widened the negative test, and corrected the
compatibility statement. Before opening the PR: the check that nothing in MLX
relied on the conversion covered the build MLX ships by default
(MLX_METAL_JIT=OFF, every `.metal` file compiled) and not a JIT build; a JIT
build instantiates the same templates from the same headers at run time, but
none was built or run. Running test_compile / test_fft / test_fast once on an
MLX_METAL_JIT=ON build would close that.

## Proposed PR

**Title:** Make complex_t's conversion to a two-lane vector explicit

**Body:**

#3981 ("Enable half-precision complex Metal FFT kernels") gave `complex_t` in
`kernels/complex.h` four implicit constructors from `vec<T, 2>` and four
implicit conversion operators to `vec<T, 2>`, one per address space.
`complex.h` is part of the preamble that every Metal source compiled at run
time starts with: compiled (`mx.compile`) kernels, `mx.fast.metal_kernel`,
the gather / scatter / slice-update kernels and hadamard. With implicit
operators to `vec<T, 2>` in `complex_t`, the Metal compiler considers them in
every overload resolution that involves a complex value, and the unary and
binary op structs of the preamble contain many of those. Every runtime
compile of such a source became about twice as slow.

Measured on an M5 Max (macOS 26.6), every compile bypassing the OS cache of
compiled Metal sources (a unique comment prepended to the source):

| source | v0.32.0 | v0.32.4 | v0.32.4 + this change |
|---|---|---|---|
| the runtime preamble with one trivial kernel (median of 7) | 29.8 ms | 95.6 ms | 41.4 ms |
| seven fused kernels of a small program (mean of 21 compiles) | 48.3 ms | 116.1 ms | 60.6 ms |

(The builds measured carry a few unrelated patches; on v0.32.4 they change the
preamble only in four lines of binary_ops.h. Each column's sources were dumped
from a run of the same small program on that build.)

A process whose kernels are not in the OS cache pays this in its first calls:
a vision transformer's first call took 3.47-3.61 s on v0.32.4, 2.09-2.33 s
with this change and 2.22-2.24 s on v0.32.0, and a small LoRA training
step's 11.08-11.69 s, 6.67-6.99 s and 6.32-6.39 s (3 processes each, every
compile missing the OS cache). Of the eight
conversions only the four operators cost compile time; making only the
constructors explicit changed nothing (100-107 ms against 102-109 ms for the
preamble).

The change:

1. The four `operator vec<T, 2>()` become `explicit`.
2. The templated conversion operators to scalars, `operator U()`, are
   restricted to scalar `U` (`is_scalar_v<U>`, which also excludes complex
   types and so replaces `!is_complex_v<U>`). Without this, making the
   operators explicit is not enough: `float2 v = c;` still compiles, through
   `operator U()` with `U = float2` (`is_convertible_v<float, float2>` holds,
   Metal broadcasts a scalar to a vector), and gives `(real, real)` instead of
   `(real, imag)`. Written as `is_scalar_v<U>` instead of `!is_complex_v<U>`
   it costs no compile time (preamble 39.1 ms against 39.7 ms with step 1
   alone); added as an extra `is_scalar_v<U> &&` it costs about 4 ms.
3. Operators between a complex value and a vector are declared deleted: every
   binary operator Metal defines on vectors (`+ - * / % == != < <= > >= & | ^
   << >> && ||`) with the complex value on either side, and the compound
   assignments (`+= -= *= /= %= &= |= ^= <<= >>=`) of a thread, threadgroup or
   device vector from a complex value. Without them, once the vector
   conversion is gone, `c + float2(1, 2)`, `float2(1, 2) + c`, `v += c`,
   `c * float2(1, 2)` or `c == float2(3, 4)` resolve to Metal's built-in
   vector operator through the scalar conversion and use the real part in
   every lane: `(4, 5)` instead of `(4, 6)` for `3+4i + (1, 2)`. On v0.32.4
   all 28 forms probed were ambiguous and did not compile; with this change
   they still do not ("overload resolution selected deleted operator"). They
   join overload resolution only when an operand is a complex value; the
   preamble compiles 0.9 ms slower with them (41.0 against 40.0 ms, median of
   7).

Probes against the runtime preamble (one `mx.fast.metal_kernel` per probe,
run on the GPU with the inputs `3+4i, -1.5+0.25i, -2i, 7, ...`, two processes
per build, identical). "Steps 1 and 2" is this change without step 3:

| source | v0.32.4 | steps 1 and 2 | this change |
|---|---|---|---|
| `float2 v = c;`, `v = in[0];`, a function argument or return value, `v.xy = c`, `fma` / `max` / `select` with `float2` arguments, `vec<bfloat16_t, 2> w = cb;`, `half2 w = c32;` | (3, 4) | compile error | compile error |
| `c + float2(1, 2)`, `float2(1, 2) - c`, `c * float2`, `float2 / c`, `v += c`, `c == float2`, `c < float2`, `int2(7, 9) & c`, `int2 << c`, threadgroup / device `+=`, ... (28 forms) | compile error (ambiguous) | compiles, real part in every lane, e.g. (4, 5) | compile error (deleted) |
| `float2(c)`, `static_cast<float2>(c)`, `vec<float, 2>(c)`, threadgroup `float2(t[0])`, `half2(c32)` | (3, 4) | (3, 4) | (3, 4) |
| `float2(c32)`, `half2(c)`, `float3(c)`, `float4(c)` | real part in every lane | compile error | compile error |
| `c32 * half(2)` | (6, 8) | compile error (ambiguous) | compile error (ambiguous) |
| `complex64_t c = float2(3, 4);` (constructor, unchanged) | (3, 4) | (3, 4) | (3, 4) |
| `cond ? c : float2(1, 2)` | compile error (ambiguous) | (3, 4) | (3, 4) |
| `float`, `half`, `bfloat16_t`, `int`, `uint8_t`, ... from `c` | (3, 0) | (3, 0) | (3, 0) |
| `complex32_t`, `complex_t<bfloat16_t>` from `c`; `c + c`, `c * c`, `c + 1.0f`, `1.0f / c`, `c % c`, `c == c` | as before | as before | as before |

With step 1 alone, `float2 v = c;`, `v = in[0];`, `out[0] = in[0];` and
`half2 v = c32;` still compile and give (3, 3).

Compatibility. Nothing in MLX relied on any of this: every `.metal` file
under `kernels/` compiles to byte-identical AIR with v0.32.4's `complex.h` and
with this one, at the build's deployment target (50 of 50 files) and at
`-std=metal3.1` and `metal3.2` (39 and 40 files; the others need a newer
language version with either header), with the same warnings; the built
`mlx.metallib` is byte-identical, so the metallib's code, including the
half-precision complex FFT kernels #3981 added, is unchanged. The
runtime-compiled sources are exercised by the tests below. What stops
compiling, in a source compiled at run time (for example a
`mx.fast.metal_kernel`):

- an implicit conversion of a complex value to a vector, including passing it
  where a vector is expected (an argument of `fma`, `max` or `select` with
  vector arguments, a return value, `v.xy = c`) and `complex_t<bfloat16_t>`
  to `vec<bfloat16_t, 2>`. On v0.32.4 these gave `(real, imag)`; write
  `vec<T, 2>(c)`;
- an explicit cast to a vector whose lane type or width differs from the
  complex type's: `float2(complex32_t)`, `half2(complex64_t)`, `float3(c)`,
  `float4(c)`. On v0.32.4 these compiled and gave the real part in every
  lane; `vec<T, 2>(c)` with `T` the complex type's lane type still gives
  `(real, imag)`;
- `complex32_t * half`. On v0.32.4 it compiled and gave the right value
  (`complex64_t * float` did not compile there). Write `h * complex32_t(x)`.

Operators between a complex value and a vector do not compile, as on v0.32.4.
One form compiles that did not: a conditional expression with a complex value
in one branch and `vec<T, 2>` in the other is now `complex_t<T>`.

Tests:

- `test_custom_kernel_complex_vector_conversion` (test_fast.py): in a custom
  kernel, `float2(c)`, `static_cast<float2>(c)`, `vec<float, 2>(c)` and a
  local copy give `(real, imag)`; three implicit conversions, five operators
  between `complex64_t` and `float2` (`c + v`, `v + c`, `v += c`, `c * v`,
  `c == v`), `float2(complex32_t)` and `float4(c)` fail to compile; complex
  arithmetic and the conversion to a scalar are unchanged.
- `test_compile_complex_elementwise` (test_compile.py): every unary and
  binary op the GPU supports for complex64 (25 unary, 11 binary), mixed
  complex / real expressions, `where` and `astype`, fused, against the
  unfused ops.
- `test_complex_gather_scatter` (test_array.py): gather (the `gather_front`
  and general kernels), scatter-add, `take_along_axis` and its vjp (the
  summing scatter along an axis), masked scatter and slice update over
  complex64, against numpy. (The GPU scatters only sum complex values; the
  other scatter reductions of complex64 raise before any kernel is built.)
- `test_fft_algorithms_complex64` (test_fft.py): fft, ifft, rfft and irfft at
  one size per GPU algorithm (Stockham power of two and mixed radix, Rader,
  Bluestein, the four-step power-of-two and Bluestein paths), against numpy
  in double precision, error bound 1e-5 of the largest output.

Results (MLX's python suite on the GPU, the whole suite on both builds, the
same test files):

| test | v0.32.4 | v0.32.4 + this change |
|---|---|---|
| `test_custom_kernel_complex_vector_conversion` | 5 subtests FAIL ("RuntimeError not raised": the three implicit conversions, `float2(complex32_t)` and `float4(c)` compile) | ok |
| `test_compile_complex_elementwise` | ok | ok |
| `test_complex_gather_scatter` | ok | ok |
| `test_fft_algorithms_complex64` | ok | ok |
| the rest of the suite | every other result line identical | |

No test fails with this change that passes without it. The half-precision
complex FFT kernels are not reachable from MLX's API (`fft.cpp` selects only
the `float` / `float2` instantiations), so no test runs them; their code is
unchanged (byte-identical AIR and metallib, above).

## Notes for metaljax (not part of the PR body)

### Before this goes upstream (the final review, 2026-11-22)

Nothing here affects metaljax 0.12.0: MLX's own kernels and the plugin's use
none of these forms (byte-identical AIR and metallib; 786 arrays computed on
r4 and r6 bitwise equal). They concern Metal sources a user writes for
`mx.fast.metal_kernel`, and the text of the PR above, which is not accurate
for them yet (`logs/jax0120/mlxfix/workflow-result-final.json`; the probes
are `review-mlx-change/r2/out/p4-cmp.txt`, `p5-cmp.txt`, `p6-summary.txt`):

1. Forms that compiled on v0.32.4 with `(real, imag)` and still compile, now
   with another value (input 3+4i): brace-elided aggregate initialization
   (`float2 a[2] = {c, c}` gives (3, 3) and (0, 0); `struct {float2 p;} s =
   {c}` gives (3, 0)) and multi-argument vector constructors (`float3(c,
   5.0f).xy` gives (3, 5)). The body's "what stops compiling" list does not
   cover them. Either state them (commit message, PR body, header comment,
   the probe table and the negative test), or replace step 1 with a
   conversion operator template constrained to exactly `vec<T, 2>` (the
   reviewer's variant: preamble 50.8 ms against 41.8 ms for this change and
   98.2 ms for v0.32.4; its values were not run).
2. Packed vectors: the deleted operators match `vec<U, N>` only. `c +
   packed_float2`, `packed_float2 + c`, `p += c` and `p == c` were ambiguous
   compile errors on v0.32.4 and compile with this change, using the real
   part in every lane ((4, 5) for 3+4i + (1, 2)). "Operators between a
   complex value and a vector do not compile, as on v0.32.4" is wrong for
   them. A candidate proven on both builds: the deleted templates
   constrained by `is_vector_v<V>`; its preamble cost needs measuring.
3. The commit message of ba9703ced gives round-1 numbers in places (preamble
   95.8 / 29.8 / 41.0 ms, kernels 115.6 / 47.8 ms, and first calls read on
   the round-1 runtime); the body above has the round-2 ones. Use one set.
   "Write `h * complex32_t(x)`" should read `c32 * complex32_t(h)`.
4. The body's first-call seconds "on v0.32.0" are the released metaljax
   0.11.9, a different build of the application, whose first call differs
   from this one's outside the compiles too. For upstream give v0.32.4
   against v0.32.4 + this change, or label the third number.
5. No `MLX_METAL_JIT=ON` build was compiled or run (stated at the top).
6. Separate and older than this branch: `print_complex_constant`
   (`mlx/backend/common/compiled.h`) prints 7 digits and a bare `nan`, so a
   fused kernel with a complex NaN constant fails to build and other complex
   constants can be 1 ULP off. It needs its own branch.

### Measured column labels

"v0.32.0" = the runtime of the released metaljax 0.11.9 (our fork's
vendor/0.32.0 build), "v0.32.4" = vendor/0.32.4 without this branch (SDK r4,
arm A's runtime), "this change" = vendor/0.32.4 with this branch (SDK r6).
Logs under `logs/jax0120/mlxfix/`: preamble `cb/pre-real-r2.tsv`, dumped
kernels `cb/dump-kernels-r2.tsv`, probes `r2/probes/cmp-r4-r5-r6.txt`,
round-2 preamble variants `r2/pre-final.tsv` (r5 40.04 ms, written-out
deleted operators 40.96, the header's macro text 40.95, medians of 7) and
`r2/pre-variants.tsv`, step-2 variants `cb/pre-variants.tsv`, AIR
`r2/air/air-cmp.txt`, suite `suite/cmp-r4-r6-gpu.txt`.

### How metaljax hit it, and the effect there

metaljax 0.12.0a1's first calls were 1.6-2.1x slower than 0.11.9's whenever
the OS cache of compiled Metal sources was cold
(`logs/jax0120/firstcall/firstcall-investigation.md`). Arms: A = today's main
(plugin ec64bf6c, SDK r4); N = the same plugin source built against SDK r6
(plugin e19f857a); O = the released 0.11.9. Every library compile forced cold,
one model per fresh process, arms rotating, 3 processes per arm (`m2/c-*`,
`m2/t-sweep51-salt`):

| row (field) | A | N | O |
|---|---|---|---|
| siglip2-so400m, first call (s) | 3.61, 3.53, 3.47 | 2.12, 2.33, 2.09 | 2.24, 2.22, 2.24 |
| gemma4-e2b-bf16, first call (s) | 5.80, 5.75, 5.77 | 3.45, 3.55, 3.53 | 3.48, 3.52, 3.58 |
| lora-gemma4-e2b, first step (s) | 11.69, 11.08, 11.16 | 6.79, 6.99, 6.67 | 6.39, 6.32, 6.34 |
| qwen3-06b-keras, first call (s) | 3.81, 3.62, 3.60 | 2.20, 2.29, 2.23 | 2.24, 2.23, 2.22 |
| gemma4-12b-bf16, first call (s) | 11.45, 10.85, 10.75 | 7.20, 7.51, 6.80 | 6.88, 6.37, 6.34 |
| texmo, 51 configs' first calls summed (s) | 45.02, 44.50, 44.50 | 34.75, 35.04, 34.80 | 33.22, 33.39, 33.10 |
| mean compile per library, siglip / e2b / lora / qwen / 12b (ms) | 126.6 / 112.1 / 124.0 / 109.2 / 105.9 | 68.4 / 57.9 / 66.0 / 56.6 / 57.1 | 56.4 / 46.9 / 54.0 / 45.6 / 45.1 |

texmo geomean first-call ratio against O: A 1.226, N 1.034; configs above
1.5x O in every sweep: A 8, N 0. N is at O's level on siglip, e2b and qwen
and above it on LoRA (+0.47 s, +7 % on the means; paired readings +0.34 to
+0.67 s) and 12b (+0.64 s, +10 %; paired +0.32 to +1.14 s). In round 1 (runtime r5,
without step 3) LoRA was N 6.33-6.63 s against O 5.97-6.04 s, and a
reviewer's rerun N 6.39-7.03 against O 5.97-6.00 s: the LoRA residual is
about 0.6 s (9.5 %) pooled over the four batteries (the final check's
included: N 6.28-7.12 against O 5.96-6.00 s), 0.47-0.68 s (7-11 %) per
battery and 0.29-1.16 s per paired reading; it matches the remaining ~11 ms
per library times LoRA's 95 libraries. On siglip and e2b N still spends 0.45-0.6 s more per process compiling
libraries than O, yet its first call is at O's level; why the rest of N's
first call is that much shorter than O's was not measured (O is a different
plugin build).

Steady state is unchanged: A against N, 2 processes per arm in both orders
(`m2/s-*`, `m2/t-steady60`; readings A / N): siglip step
37.92, 37.56 / 37.48, 37.46 ms; LoRA step 112.50, 112.89 / 112.61, 112.49
ms; e2b decode 16.8, 16.7 / 16.7, 16.7 ms/token; qwen decode 5.1 on all;
12b decode 56.4 on all; outputs identical on A and N. texmo ms/step over 60
configs, geomean N/A 0.997 (pair A-then-N 0.997, pair N-then-A 0.996); one
config moved more than 2 % the same way in both pairs (tc027, N faster: 0.90
and 0.94), and alone, 3 processes per arm, it read A 3.754, 3.746, 3.726 and
N 3.745, 3.260, 3.742 ms. Over every steady battery (the final check's
included) the r6 build ran tc027 about 10-13 % faster in 4 of 7 processes; A
never did (0 of 10) and r5 never did (0 of 3). The cause was not measured;
it is not a regression, and a gate on the new runtime will see this cell at
two levels. What the deleted
operators of step 3 cost, r5 (steps 1 and 2) against r6 in one battery
(`cb/r5-r6.tsv`, `m2/t-sweep51-r5r6`): the preamble 38.9 against 39.7 ms
(median of 5), the seven dumped kernels 58.3 against 58.2 ms (mean of 35),
texmo's 51 cold first calls 1.015x (geomean; sums 34.05-34.23 against
34.60-34.74 s).

### What remains

A compile per library is still about 10-12 ms slower than on v0.32.0 (60.6
against 48.3 ms for the seven dumped kernels; the preamble 41.4 against 29.8
ms). The investigation's bisect of complex.h places about 5.5 ms of it at
c4111f8c (#3970, templated complex lanes) and about 3.4 ms at 4089fd56
(#4644, numpy-style complex division); neither was isolated or changed here.

### Integration and artifacts

Merged --no-ff as the 32nd branch. vendor/0.32.4 = 3c94b5826 (tree
af5c9ad4), rebuilt from v0.32.4 with tools/integrate.sh +
fuse8/nits/integrate_all.sh; the 31st merge's tree is 7f35b83e (= the head
before this branch, d5cc882a2) and the new tree differs from round 1's
(ea60f195a, tree 44e7070b, kept as backup-r7/vendor-0.32.4) by exactly the
round-2 diff of the branch (patch-id equal). The integration rebuilds every
merge, so 3c94b5826 does not descend from d5cc882a2 or ea60f195a: moving a
vendor/0.32.4 that points at either is a forced (non-fast-forward) update.
Patch series regenerated: 32/32 apply with git am and reproduce their branch
trees; patches 01-31 byte-identical to before. Build
`mlx-rebase-build-fork6(-raw)` from a clean worktree at 3c94b5826, offline
(17F109 toolchain DMG read-only, FetchContent sources from fork3's _deps,
FETCHCONTENT_FULLY_DISCONNECTED=ON), 97 s, 0 warnings. SDK
`mlx-rebase-sdk-r6`: libmlx_metaljax c0b31bc2... (r4 0e16acd2 and r5
83c4d915 differ: the embedded preamble text and the build directory name in
the compiled-in metallib path), mlx.metallib 3fe5b1a1... (= r4),
libjaccl_metaljax 66c7434f... (= r4); include/ differs from r4 only in
mlx/backend/metal/kernels/complex.h.
