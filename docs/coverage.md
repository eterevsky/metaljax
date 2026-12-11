# Coverage and known gaps

On the 0.12.0 release (jax 0.12.0.1, the pin of the 0.12 line), the test
suite of the pinned jax release executed 29,708 tests with **99.58 %
passing** — 29,582 passed / 126 failed (plus 7,097 skipped and 35 error
nodes), measured 2026-11-26 on the release binary. Every failure and
error is on the list of expected ones
(`notes/data/pinned-0.12.0.1-failures.txt`, each entry with its class and
reason); two tests on the draft of that list passed (the sparse tests the
MLX fused-kernel-name fix cured) and the list, regenerated from this run,
no longer names them. The failures concentrate in
`export_harnesses_multi_platform_test` (44), `lobpcg_test` (27),
`x64_context_test` (13 — the f64 policy below), `lax_test` (9),
`api_test` (5), `export_test` (5), `shape_poly_test` (4) and
`xla_transform_test` (4). (0.11.9, on jax 0.11.2: 28,679 passed / 135
failed, 99.53 %.) Every remaining failure has been individually examined
and classified with evidence (`notes/jax-test-suite-2026-07.md`, and the
list above for the 0.12 pin); they fall into three groups:

**Intentional (platform constraints, will not change):**

- **No float64.** Metal GPUs have no f64 ALUs. A program that mentions
  an f64 value fails at compile time (`UNIMPLEMENTED: metaljax-native:
  element type f64`) rather than run silently in f32. That includes
  creating an f64 array with `jnp.array` and passing one through a
  jitted function unchanged; there is no downcast switch. Keep
  `jax_enable_x64` off. Same policy for complex128. (`jax.device_put` of
  an f64 NumPy array is accepted: with x64 off jax converts it to f32
  itself, as on every backend; under x64 the Metal array is labelled
  float64 but holds f32 values — 1e300 reads back as inf — and no program
  can consume it.)
- **One physical device.** `pmap`/`shard_map`/collectives **work on a
  single device** (replica groups of size 1); actual multi-device
  sharding has no hardware to run on.
- **Denormals flush to zero** on the GPU (hardware behavior); tests
  asserting subnormal outputs (e.g. `jnp.spacing`) differ from CPU.
- **NaN sign and payload** do not survive float arithmetic, float
  conversions or a float select (GPU behavior): every NaN such an op
  produces or passes through comes back as the canonical +NaN (0x7FC00000
  in f32, the matching quiet NaN in f16/bf16/f8). Moves keep the bits —
  host transfers, copies, identities, donation, layouts and the host
  callback bridge are bit-exact, signalling NaNs included — so a NaN that
  only travels arrives unchanged. Tests asserting a -NaN or a payload after
  compute differ from CPU.
- **Complex special values at inf/NaN poles** for a handful of
  transcendentals (log/trig/hyperbolic family) follow MLX's kernel
  semantics rather than C99. Finite inputs match CPU; full C99 pole
  behavior would need per-element branches in hot paths (policy: not
  worth the slowdown). `sqrt`/`rsqrt`/`exp`/`expm1`/`abs`/`sign`
  are rebuilt for C99 special values (their remaining accuracy gaps are
  listed in `notes/complex-tan-2026-11.md`); `tan`/`tanh` are computed in
  XLA:CPU's own formulation, as one Metal kernel with its own expm1 and
  sin/cos (the GPU's real cos/sin are 2-3 ULP, and tanh's 4cos^2(Im z)
  denominator doubles that wherever |Re z| is small), so both components
  stay within 3 ULP of the correctly rounded value across the plane
  (XLA:CPU 4-5; MLX's kernel lost the small one once |Re|, resp. |Im|,
  passed ~2) and the special values are XLA:CPU's. The kernel does not fuse
  with its neighbours: complex tanh inside a compiled loop body or a fused
  chain costs 1.3-4x the old lowering, growing with array size (4x at 1e7
  elements per step); complex tan got 3-5x faster. The cost table is in
  the notes.

**Remaining audited gaps** (every one re-examined during the 0.11.0
parity campaign and approved as-is; each carries evidence in
`notes/jax-test-suite-2026-07.md`):

- *Ordered-effect residue*: `buffer_callback` is rejected by a jax-side
  platform allowlist (`buffer_callback.py` hard-codes cpu/cuda/rocm/oneapi)
  and hands the callback XLA-runtime buffer objects a plugin cannot make —
  not reachable from a plugin. (`emit_python_callback`, jax's other
  allowlisted entry point, is answered for metal by the loader since 0.12.0,
  so `pure_callback`/`io_callback`/`debug.*`/checkify run jax's own
  lowering rules and hand the callback what CPU does: CPU `jax.Array`s,
  an empty mesh, jax's result checks. That needs the CPU backend listed,
  e.g. `JAX_PLATFORMS=metal,cpu`; with metal alone `pure_callback`,
  `io_callback` and `debug.*` raise jax's own "failed to find a local CPU
  device" error, as on any accelerator (checkify's runtime check needs no
  CPU device and runs). Divergences: an AOT `Compiled` object called from
  its own callback runs re-entrantly on CPU and raises on metal. And, from
  jax's cache key rather than the plugin: a jit calling itself from its own
  callback computes when the outer call runs under `default_device(metal)`
  (the inner call, under the callback's `default_device(cpu)`, is a second
  executable, as on any accelerator), while with the outer call under
  `default_device(cpu)` jax raises "Recursively calling jit".)
- *`testSincInfinities`, FD-reference gradient corners*: fail on the
  CPU backend too, or the test's finite-difference reference is
  numerically meaningless in f32 (documented with numbers).
- *Better-than-reference cases*: shape-polymorphic `jnp.insert` /
  `jnp.nonzero` — the harness asserts `NotImplementedError` because
  jax's CPU path cannot lower them; ours can, and values match CPU on
  concrete shapes. We fail these tests by succeeding.
- *`test_dce_sink_prevents_xla_dce`*: needs optimized-HLO text
  retrieval (`PJRT_Executable_OptimizedProgram`), a debugging surface
  we have not implemented.

**Supported** (each verified against the CPU backend): sorting
(`sort`/`argsort`/`top_k`/`approx_top_k`/`median`/`percentile`/
`unique`, key-value and **multi-key lexicographic** sorts —
`jnp.lexsort`, `unique(axis=)`, set operations — IEEE total-order NaN
handling, complex lexicographic order); convolutions (1/2/3-D float,
integer — exact, and complex; strided, dilated, grouped, transposed,
and their gradients); the full scatter family (windowed,
out-of-bounds-dropping, arbitrary elementwise bodies); general
`reduce`/`reduce_window` bodies and pooling with gradients
(`select_and_scatter`, `select_and_gather_add`); complex64 end-to-end
(arithmetic, FFT, linalg); linear algebra via LAPACK semantics on the
host (QR, eigh, eig, SVD, LU, Cholesky, triangular_solve, Schur,
Hessenberg — CPU-bound in every backend, free on unified memory; since
jax 0.11.2, jax refuses bfloat16/float16 inputs to these at trace time on
every backend); single-device `pmap`/`shard_map` with the full collective set;
`rng_bit_generator` (Philox and ThreeFry, **bit-exact vs CPU**, so the
`rbg`/`unsafe_rbg` PRNG implementations work); int4/uint4 and all
float8 dtypes (emulated: exact values in wider storage, grid-quantized
converts, 4-bit wraparound); host callbacks (`jax.debug.print`,
`pure_callback`, `io_callback`, checkify — the callback sees what it sees
on CPU, CPU `jax.Array`s it may keep); shape-polymorphic `jax.export` of
all of the above except the callbacks (which `jax.export` refuses on
every backend); `popcnt`/`count_leading_zeros`; sparse (BCOO/BCSR)
workloads.

Unsupported constructs fail loudly at compile time with the op named —
nothing silently falls back to CPU or returns wrong dtypes.

See also [known limitations](limitations.md) (performance and operational
issues) and the changelog's [*Known costs in 0.12.0*](../CHANGELOG.md#0120).
