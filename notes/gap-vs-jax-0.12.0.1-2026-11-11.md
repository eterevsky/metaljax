# The remaining gap between metaljax and JAX 0.12.0.1 (2026-11-11)

Measured on main `fdc702f` with its plugin binary (`frozen-j012-merge12-0a7110e4`) and the MLX it
ships (vendor/0.32.0 @ 661b2e38, staged 2026-09-10). "CPU" means stock JAX 0.12.0.1 on XLA:CPU
in the same venv. Everything here was measured or re-checked on 2026-11-11 unless a line says
otherwise; evidence paths are at the end.

## 1. Bottom line

- **Upstream test suite:** 29,571 passed / 129 failed (99.57 %), 35 errors. Nothing regressed
  against the 2026-10-28 baseline (185 failures on the old binary); 56 of those are fixed.
- **That number overstates coverage.** CPU passes 32,477 tests in the same suite. Metal runs and
  passes 29,498 of them (90.8 %). 2,846 are skipped on Metal, 113 fail, 20 are not generated.
  - 1,460 of the skipped tests need more than one device.
  - 1,171 sit behind upstream device gates that never try Metal; forced to run, 1,148 pass.
  - 125 hide real feature gaps (DLPack export, persistent compile cache, and four more).
- **Of the 129 failures, 2 are wrong values** (an MLX kernel-fusion bug). The rest are f64 (52),
  jax.export platform lists (49), test-harness artifacts (18), unsupported features (7) and the
  subnormal flush (1).
- **The upstream suite does not see most of the known wrong-value bugs.** Section 3 lists about
  twenty classes that plain jax code can reach on main today. Nine are already fixed in our MLX
  fork and wait for the MLX update to ship; the others are queued, paused or have no owner.
- **New findings from this review** (none was known before):
  - max/avg pooling refuses to compile above a size cap that ordinary ImageNet batches exceed;
  - `jnp.linalg.solve` / `inv` run 25-150x slower than CPU;
  - complex `tan` / `tanh` lose accuracy in their small component;
  - `.at[].set` with duplicate indices is nondeterministic from call to call;
  - the persistent compilation cache silently does nothing;
  - f64 pass-through, which the docs describe as working, was never implemented in the native
    plugin.

## 2. The upstream test suite

### 2.1 Totals

| | passed | failed | skipped | errors |
|---|---:|---:|---:|---:|
| CPU (same venv, metaljax installed) | 32,477 | 12 | 4,325 | 2 |
| Metal | 29,571 | 129 | 7,098 | 35 |

- The runner's `summary.csv` reports 6,386 skips for Metal: it drops the 712 skips of the 24 files
  in which every test is skipped. The pass rate is unaffected.
- The 35 Metal errors: 33 are teardown errors on compilation-cache tests that are already counted
  as skipped; 2 are import errors that CPU has too (`state_test`, `hypothesis_test_util_test`: the
  venv has no `hypothesis`).
- 73 tests run and pass only on Metal (CPU skips them).

### 2.2 The 129 failures

| Kind | Count | What a user would notice | Status |
|---|---:|---|---|
| f64 arithmetic under x64 | 43 | any f64 computation raises at compile | accepted policy (39 on the 0.11.0 list, 4 whitelisted 2026-11-02) |
| f64/c128 values only created or moved | 9 | `jnp.array(1.0, dtype=float64)` under x64 raises; so does an identity jit on an f64 argument | decided 2026-11-11: keep raising (joins the f64 whitelist). The 2026-08-11 verdict, "match Stage 1" (pass-through), was never implemented |
| jax.export platform lists without 'metal' | 49 | nothing: the tests export for cpu/cuda/tpu and call on Metal; results are bit-identical to CPU | approved 2026-07-31; closes only with an upstream test patch |
| shape-poly `insert` / `nonzero` | 4 | nothing: Metal succeeds where the test expects an error; CPU now succeeds too | approved 2026-07-31 (as "better than CPU"; now "equal to CPU") |
| complex-plane accuracy, wrong mpmath reference | 9 | nothing: CPU fails the same tests | CPU also fails |
| logging tests | 2 | nothing: they need `JAX_PLATFORMS` unset; CPU fails them the same way | harness |
| custom-call coverage | 1 | nothing: fails (on CPU too) because the loader declares its 10 `metaljax_*` targets stable so jax.export can serialize linalg and callbacks | on the 0.11.0 approved list |
| compilation-cache test state leak | 1 | nothing from this test (but see 4.1) | harness |
| finite-difference reference | 1 | nothing: grads match CPU to f32 rounding | accepted 2026-07-31 |
| bf16 subnormal flush | 1 | bf16/f32 values below ~1.2e-38 become 0 | accepted (hardware) |
| XlaTransform extension | 4 | registering a user HLO pass raises | on the 0.11.0 list; reopened 2026-08-11, not done |
| optimized-HLO text | 1 | `compiled.as_text()` shows un-inlined calls | wontfix ruling 2026-07-31 |
| buffer_callback | 1 | `jax.experimental.buffer_callback` raises (jax-side platform list) | approved; needs upstream |
| `solve` inside shard_map | 1 | `jnp.linalg.solve` / `inv` / `slogdet` of an operand that varies over a mesh axis raises TypeError | on the 0.11.0 list; no specific ruling |
| sparse BCOO, MLX fusion bug #8 | 2 | **silent wrong values** (see 3.2) | tracked-open since 2026-08-05; **fixed 2026-11-12** by MLX fork branch 31 (`notes/mlx-fusion-bug8-2026-11.md`); both pass on arm R5 |

11 of the 129 fail the same way on CPU; 118 are caused by metaljax.

### 2.3 The 2,846 tests CPU passes and Metal skips

| Group | Count | Meaning |
|---|---:|---|
| Need more than one device | 1,460 | CPU fakes 8 devices; Metal has one. Cannot be tried. |
| Upstream device gates (`run_on_devices('cpu')` and similar) | 1,171 | Forced to run: 1,148 pass (callbacks 179, control-flow sweeps, eig/schur/sqrtm, scaled matmul, mutable arrays...). 7 fail for reasons that are not Metal bugs (6 finite-difference tolerance, 1 ill-posed input). 15 then need more devices. 1 skips itself because Metal is accurate where CPU is not. |
| DLPack | 68 | Import into Metal works (37 pass). **Export fails (31)**: refused inside jax/jaxlib. |
| Persistent compilation cache | 32 | **Gap**: nothing is written, with no warning (see 4.1). |
| buffer_callback | 27 | **Gap**: jax registers no metal lowering. |
| sparse `spsolve` | 13 | **Gap**: no metal lowering. |
| Python buffer protocol | 12 | **Gap**: `memoryview(metal_array)` refused by jaxlib; `np.asarray` works. |
| QR with column pivoting | 10 | **Gap**: no `geqp3` lowering; Accelerate has the routine. |
| Apply to no non-CPU backend | 51 | CPU-only export artifacts 36, CPU LAPACK FFI 12, others 3. |
| f64 | 2 | policy |

### 2.4 What the suite does and does not cover

- **Equal to CPU, test for test:** FFT at ordinary sizes, jax.image, scipy.special / stats / signal /
  ndimage / optimize / interpolate, ode, jet, random (all five files), vmap and batching, custom
  derivatives, sparsify.
- **Never run on either side:** `tests/pallas/` (65 files) and `tests/numerics/` (elementwise
  accuracy): the runner globs only `tests/*_test.py`. `state_test` does not import without
  `hypothesis`; with it installed, CPU passes 174/174 and Metal fails 1 (duplicate-index
  scatter-set, see 3.2).
- **Blind spot:** none of the wrong-value classes in 3.1 fails an upstream test. `fft_test` passes
  109/109 while the shipped MLX has FFT bugs at ordinary sizes.

## 3. Wrong values on main today

### 3.1 Fixed in the MLX fork, not in the MLX the plugin ships

All close with the MLX update (rebase onto v0.32.4, then one re-vendor). The tests that prove the
fixes are held outside main because they fail on the shipped MLX: `test_cumulative_nan` (400),
`test_misaligned_view` (118), `test_mlx_fixes` (83), `test_view_layout` (599).

| Bug | Reach |
|---|---|
| `cummax` / `cummin` drop NaN | plain jax; hides divergence, harmless on finite data |
| stale contiguity flags after a narrowing bitcast or a reshape of a transpose | plain jax view / transpose chains |
| widening bitcast of a byte slice at a misaligned offset reads the wrong address | byte-buffer parsing, packed formats |
| FFT: out-of-bounds writes corrupt other FFTs in the program; Bluestein `irfft` ignores a non-real DC term | plain `jnp.fft` at ordinary sizes |
| FFT between 2^20 and 2^24 points: INTERNAL error or silently wrong | long 1-D transforms |
| sorting rows longer than ~2.09M elements (1.05M complex) | `sort` / `argsort` / `top_k` on long rows |
| 32-bit index overflows past 2^31 elements | arrays of 2-26 GB only |
| convolution overflows: > 32,767 output channels, filters wider than 32,768 taps | vocabulary-sized conv heads, long FIR filters |
| complex divide and power at extreme magnitudes give inf/NaN | complex64 with \|z\| > ~1.8e19 or < ~1e-19 |

### 3.2 Not fixed anywhere yet

| Bug | Reach | Status |
|---|---|---|
| MLX fusion bug #8: after one specific earlier op in the process, a plain f32 `zeros((22,5)).at[r,c].add(u)` drops ~25 % of its elements | narrow known trigger, mechanism unexplained; `no_fuse` cures it | **fixed 2026-11-12**: fused kernels with colliding names (constants written without separators), MLX fork branch 31 `compiled-constant-names`; `notes/mlx-fusion-bug8-2026-11.md` |
| quantized f16 int4 matmul returns NaN where CPU gives 0 | prefill-shaped int4 layers whose partial sums overflow f16 | fixed upstream in v0.32.4; arrives with the MLX update |
| complex `0 ** 0.0` is 0 (CPU: 1) | `jnp.power(z, 0.0)`, `z ** 0j`, `jnp.vander` on complex input holding 0; `z ** 0` with an integer exponent is right | needs a fork fix; planned with the MLX update |
| `x * mask.astype(float32)` gives NaN where CPU gives 0 for a masked NaN/inf | masked-loss pattern under jit. Metal does plain IEEE arithmetic; CPU's 0 comes from XLA's simplifier, and CPU eager also gives NaN | algsimp, paused |
| signed int32/int64 overflow: `(x + 1) > x` folds to True at INT_MAX | comparisons of a wrapped expression with its own operand, under jit; the wrapped values themselves are right | intwrap, paused |
| `dynamic_slice` / `dynamic_update_slice` with a uint32 start >= 2^31 use row 0 (CPU: last row); 64-bit starts under x64 | unsigned index arithmetic only | no owner |
| complex64 `tan` / `tanh`: the small component loses relative accuracy once \|Im z\| (or \|Re z\|) passes ~2 and is exactly 0 from ~8.6 | CPU stays within 2 ULP; Metal's absolute error stays ~1 ULP of \|tan z\|; `sin`, `cos`, `exp` are fine | **new**, no owner |
| `x.at[idx].set(v)` with duplicate indices picks a different winner from call to call (CPU: last wins) | allowed by jax's documented contract, but CPU users rely on last-wins; one hidden upstream test fails | **new**, needs a decision |

### 3.3 Degenerate inputs and bit-level differences (open, small)

- `ragged_dot` with a row inside two group intervals takes the first group (CPU sums): negative
  or overflowing group sizes only.
- A NaN converted to `float4_e2m1fn` reads as NaN on the device (CPU: -0).
- `jnp.sort` on the two `fnuz` float8 types puts NaN last (CPU: first).
- e8m0 cumulative ops and hand-written non-identity reduce inits follow different rules than
  XLA:CPU's simplifier; host ingest quiets f8 signalling-NaN codes.
- Reductions over a size-1 axis return +0 or flush where CPU returns the input unchanged (-0,
  subnormals): 28 strict xfails.

## 4. Errors where CPU computes

### 4.1 Likely to be met

| Gap | Detail |
|---|---|
| **Pooling size cap** (FIXED 2026-11-12, notes/pooling-size-cap-2026-11.md: every such program compiles and matches CPU, tested to batch 8192) | `lax.reduce_window` declined at compile ("reduce_window materialization too large") when output elements x window elements > 2e8. A ResNet stem 3x3/2 max pool on 112x112x64 stops compiling at batch 111; a VGG 2x2 pool on 224x224x64 at batch 63. The **avg-pool gradient** stops ~4x earlier (batch 28 / 16). No knob lifts it. A `reshape(...).max(...)` rewrite compiles at batch 8192. Small images are far from the cap. |
| f64 values under x64 | `jnp.array(..., float64)` and any jit that touches an f64 value raise. Kept by decision (section 7); the README text that promised pass-through and `METALJAX_F64=downcast` (which no plugin or loader code reads) was corrected on 2026-11-11. `jax.device_put` of an f64 NumPy array is still accepted and stored as f32. |
| DLPack export | `np.from_dlpack(metal_array)` and `jax.dlpack.from_dlpack(metal_array)` raise; `np.asarray` works. Refused by jax/jaxlib. |
| Persistent compilation cache | `jax_compilation_cache_dir` has no effect and prints nothing. Two blockers: jax's platform list (tpu/gpu/cpu/neuron) and no `SerializeExecutable` in the plugin. |
| `solve` / `inv` / `slogdet` inside shard_map | TypeError when the operand varies over a mesh axis; the loader routes static-shape LU to jax's generic Python LU. |

### 4.2 Rare

- `x.at[i].apply(f)` and complex `x.at[i].multiply(v)` with more than 1,024 index rows, unless
  `unique_indices=True` is passed. `add` / `set` / `min` / `max` / real `multiply` work at 1e6 rows.
- `lax.rng_uniform` (legacy; `jax.random` works).
- `lax.reduce_precision` with exponent bits > 8 and mantissa < 23, or on an f8/f6/f4 operand.
- `lax.select_and_scatter` with negative padding (jax never emits it; `lax.reduce_window` with
  negative padding works since 2026-11-12).
- `jax.scipy.linalg.qr(pivoting=True)`; `sparse.linalg.spsolve`; `buffer_callback`;
  `memoryview(array)`; `serialize_executable`; memory kind `unpinned_host`; user `jax.ffi` targets;
  tiled layouts; 64-bit THREE_FRY `rng_bit_generator` (x64); XlaTransform; the private async
  collectives added in jax 0.12.
- `cost_analysis` has no flops/bytes keys; `memory_analysis` returns None.
- Hand-written StableHLO only: plain `stablehlo.dot`, `map`, `batch_norm_*`, dynamic-shape ops,
  WEAKORDER compares, custom sort comparators.

### 4.3 Robustness

- Real `RESOURCE_EXHAUSTED` near the memory limit from blocks libmalloc keeps cached (stagepool,
  queued).
- A loop kernel plan the lowering cannot express fails the whole jit instead of falling back (no
  known trigger).
- FIXED 2026-11-12 (notes/bindthread-race-2026-11.md): "no Stream(gpu, N)" INTERNAL and a
  segfault in `get_command_encoder` when a thread entered the plugin for the first time while
  another evaluated; MLX evaluated during compile without the submission lock. The residual
  source (a lazy array built on a never-bound compiling thread and evaluated on another; no
  known trigger) is CLOSED on the putcatch branch (2026-11-22): `CompileAndLoad` binds the
  thread before it lowers.
- FIXED on the putcatch branch (2026-11-22, on the v0.32.4 MLX): a bare `RuntimeError` from
  `device_put` at MLX's buffer cap (now RESOURCE_EXHAUSTED, staging block freed, callback run
  once), and a thread's first entry refused a Metal command queue -- transfer, execute, host
  read, device copy or compile -- (now RESOURCE_EXHAUSTED, the thread retries; was MLX's bare
  text, and INTERNAL for a compile); and Metal refusing the shared event every MLX eval makes
  -- an execute, a device copy or a compile, on any thread -- (now RESOURCE_EXHAUSTED, was
  INTERNAL), except that one transient refusal can instead return OK and right: in a
  program's first execute, with the program's compiled path or generated kernels retired for
  the rest of the process (an msl-scan program 4.11-4.35x slower afterwards, a counted loop
  1.19-1.24x; logs/jax0120/putcatch/rebase/review2-failure-paths/cost-C2.log lines 3, 7, 11,
  15), and at two of the steady-state positions probed (e-C2.log line 3; not timed
  afterwards). The bindthread note has the rest. The status text starts RESOURCE_EXHAUSTED;
  jax raises it as a `ValueError` from a steady jit call (q-C2.log lines 3, 7, the `execute`
  entry; jax-v0.12.0.1/jaxlib/pjit.cc:1143 raises `ValueError` for a failed status of
  `PjitFunction`'s call), and as a `JaxRuntimeError` from a transfer, a host read, a device
  copy, a compile and a program's first call (review2-failure-paths/q-C2.log lines 3, 7;
  e-C2.log line 3, where a pure_callback program's refused calls raised `JaxRuntimeError` at
  steady state too). Still open: INTERNAL at a host callback's operand settle.
- Re-entrant execution from a host callback raises or deadlocks; a segfault at interpreter exit
  with daemon threads mid-execute.
- macOS leaves ~190 bytes of kernel memory per Metal buffer once a process has held more than
  65,536 of them.

## 5. Slower than CPU

| Operation | Metal vs CPU | Cause |
|---|---|---|
| `jnp.linalg.solve`, `inv` | 25-150x slower (n=100: ~140x; n=1000: 25-42x) | the LU runs as a GPU loop, ~5,800 dispatches per call at n=100 |
| `cholesky` | 4-10x slower | host LAPACK plus graph split |
| `jax.scipy.linalg.sqrtm` | ~1000x slower (n=100: 5.2 s vs 5 ms) | nested triangular loops, dispatch-bound |
| `eigh`, `svd` | parity (1.0-1.5x) | host LAPACK |
| loop bodies that now skip the kernel for correctness | 1.4-23x | unusual spellings only; none in texmo or topconfs |

The accepted cost list for the 0.12.0 gate report (de-alias copies, callback overhead, integer
divide, bf16 recurrent rows and so on) is in the campaign record and is not repeated here.

## 6. Accepted differences

Recorded decisions: f64 arithmetic; NaN sign and payload; f32/bf16 subnormal flush; complex
special values at poles; one device; bf16/f16 sum order past 32 elements; callbacks need the CPU
backend listed; donation edge cases; `as_text()` returning None for f6 constants; a clean error
for FFTs above 2^24 (temporary, and only after the MLX update).

Accepted with a caveat:
- **f32 `x / const`**: Metal divides exactly and CPU multiplies by the reciprocal. The acceptance
  was given when the direction was thought to be the reverse.
- **Which zero a max/min tie returns**: accepted because no upstream test checks it.
- **`device_put` to `pinned_host` copies**: kept under the condition "share only if behaviour does
  not diverge"; stock CPU copies too, and sharing would be observable.

Not decisions, although some notes call them accepted: XLA simplifier rewrites with non-identity
reduce inits; linalg on host LAPACK; the plain `stablehlo.dot` decline.

## 7. Decisions

Oleg's answers of 2026-11-11 to the questions this review raised:

1. **f64**: "let's continue to raise. It's better than silently downcast." Programs that mention
   f64 keep failing at compile; the 9 create-or-move ids join the f64 whitelist; the README text
   that promised pass-through and `METALJAX_F64=downcast` is corrected.
2. **Pooling cap**: "Let's fix pooling cap." Item `j012-pool`.
3. **`solve` / `inv`**: "different rounding is ok-ish, if it's the GPU behavior". Static-shape LU
   moves to host `getrf`. Item `j012-lu`.
4. **Complex `tan` / `tanh`**: "let's fix". Item `j012-ctan`.
5. **The rest**: "if it's a minor bug and it doesn't break the upstream, it's ok to defer to post
   12.0". Deferred on that rule: duplicate-index `.at[].set`, the persistent compilation cache,
   `geqp3`, `spsolve`, the uint32 slice starts, XlaTransform, `sqrtm` speed.

Oleg's answers of 2026-11-12 to the two questions left open:

6. **`jax.device_put` of an f64 array**: "If it supports specify the device type, you specify f64
   and the actual uploaded array is f32, then raise. Otherwise, if it looks like it can support
   conversions, then leave as is." `device_put(x, device, *, src, donate, may_alias)` takes no
   dtype, and with x64 off jax itself converts an f64 array to f32 before the upload on every
   backend (the result says float32). Left as is. What remains is x64 mode only: the Metal array
   is labelled float64 and holds f32 values (1e300 reads back as inf), and no program can consume
   it. To be stated in the README.
7. **intwrap and algsimp**: "How significant is it? If it's unlikely to break models and is not
   tested, then let's defer." Both deferred past 0.12.0.
   - intwrap: only a comparison of a wrapped signed expression with its own operand inside one
     compiled kernel (`(x + 1) > x` at INT_MAX); the wrapped values are right, and unsigned
     arithmetic (RNG, hashing) is not affected.
   - algsimp: XLA's simplifier folds that change special values under jit. The one with a
     realistic trigger is `x * mask` => `select(mask, x, 0)`: a same-shape masked loss with
     inf/NaN under the mask (and the masked cotangents of its gradient) is finite on stock jax
     under jit and NaN on Metal. CPU eager gives NaN too, and a broadcast mask (`m[:, None]`) is
     not rewritten on CPU either. None of the validated models (19 model rows, texmo's 106 + 223
     configs) reaches it. First item after 0.12.0; until then the README names the difference
     and the `jnp.where` spelling.

Still open:

- Carried from before: the uint1 xfails sign-off, the narrow-float "Metal-favoured" pins, ragged
  deviation 2, non-identity reduce inits, and the cost confirmations sent on 2026-11-09.

## 8. What closes the gap

| Item | Closes | State |
|---|---|---|
| MLX update to v0.32.4 + re-vendor | all of 3.1, the quantized-matmul NaN, complex 0**0 (with a fork fix); ~1,200 held tests land | port re-applied onto main 2213e9a and validated 2026-11-21 (arm R7: tests/ 5900 passed / 134 xfailed, 607 tests that fail on the shipped MLX pass: 588 held, 9 bug-#8 tests, 10 new this round; pinned suite 126 failing, the two bug-#8 sparse ids fixed, none new; perf within 3 % of BEFORE except integer `//` / `%` 1.17-1.20x (int_safe_div), scatter_add 1.02-1.05x, threefry_loop 0.95-0.97x; the materializing pooling select arms (a window dimension past 64 under the default knobs) keep "a NaN never wins" (the closed-form XLA-exact select tried on R7, up to 2.0x / 1.53x and 2.4-3.2x the peak footprint there, was withdrawn 2026-11-22; NaN-in-window exactness deferred past 0.12.0) and cost 1.025-1.19x of BEFORE on those arms, the folds forced off included, one forced-off cell (the glob7 gradient) 1.42x in an unexplained slow mode (select round, `select/perf/table-s3.txt`, `select/review2/perf/table-r2.txt`); on NaN data the max-pool JVP on those arms returns tangent 0 for a window holding a NaN and otherwise only -inf and padding, that starts with a real -inf, where BEFORE returned that element's tangent (a regression under a constant tangent, inside the NaN deferral); jnp.argmax / argmin 0.58-0.95x of BEFORE after the plugin's redundant first-NaN override was removed (R7: 1.03-1.06x); a cold process (kernels not in the OS Metal cache) pays +2.5-2.8 s per 240 jit programs against +0.9-1.6 s on the v0.32.0 build, equal once warm; notes/mlx-vendoring-plan.md section 7); re-vendored on main 2026-11-22 (4e01ed2), the cold-process compile cost then cut by fork branch 32 (fa7a170); gated in the 0.12.0 release gates of 2026-11-25/26 (notes/release-gates-0.12.0.md) |
| intwrap | signed-overflow comparisons | deferred past 0.12.0 (section 7, answer 7) |
| algsimp | `x * mask` and the other XLA simplifier folds | deferred past 0.12.0; the `x * mask` rule first (section 7, answer 7) |
| stagepool | out-of-memory near the limit | on main 2026-11-22 (931ed4e), in 0.12.0; its costs and its share of row 15's held memory are in notes/release-gates-0.12.0.md |
| MLX fusion bug #8 | the 2 sparse failures and the scatter-add risk | fixed 2026-11-12 (fork branch 31, arm R5) |
| `j012-pool`, `j012-lu`, `j012-ctan` | the pooling cap; `solve` / `inv` speed and the shard_map failure; complex `tan` / `tanh` | all three on main 2026-11-12 (notes/pooling-size-cap-2026-11.md, host-lu-2026-11.md, complex-tan-2026-11.md) |
| Deferred past 0.12.0 (section 7, answer 5) | duplicate-index set, compilation cache, `geqp3`, `spsolve`, uint32 slice starts, XlaTransform, `sqrtm` | no items |
| Release steps | gate tooling still names jax 0.11.2; whitelist file to build and vet; README is stale; candidate, A/B battery, gate, wheel | gate tooling for jax 0.12 on main (2b9cc57, 400aeca); draft whitelist committed (2b9cc57); its regeneration from the 0.12.0 gate (the two fixed ids removed) was committed 2026-11-29, after Oleg had seen its changes; two candidates gated 2026-11-25/26 (notes/release-gates-0.12.0.md), README rewritten for 0.12.0; Oleg chose rc2 as 0.12.0 on 2026-11-27 and approved the TestPyPI upload (wheel from the frozen rc2 bundle); PyPI, tag and push wait for his own go-aheads |

## 9. Loose ends found on the way

- `scripts/run_jax_tests.py` undercounts skips (2.1) and never runs `tests/pallas` or
  `tests/numerics` (2.4).
- Own suite: `test_output_alias::test_the_holder_table_is_linear_in_the_pieces` failed once
  (38 against a limit of 25) on the binary it passed on two days earlier. Not yet looked at.
- A forced run of the gated linalg tests printed ~40 Accelerate "illegal value" messages
  (SGEBAL / CGEHRD / SHSEQR) with no test failing. Origin unknown.

## Evidence

All under `~/.cache/metaljax-bench/logs/jax0120/gap-1111/`:

- `suite-m12/`: the Metal suite run (`summary.csv`, `failures.txt`, per-file logs).
- `skips/`: the CPU run, the Metal re-runs with junit, the forced runs, `status_diff.json`.
- `triage_result.json` and `triage-*/`: every failing id with its CPU result and class.
- `inventory_result.json` and `docs/`, `owntests/`, `declines/`, `campaign/`: the four inventories
  (`docs/changelog-mapping.md` maps every jax 0.12 change to supported / declined / not applicable).
- `verify_result.json`, `verify-declines/`, `verify-values/`, `verify-audit/`: the second, independent
  check of the new findings and of this document's counts.
