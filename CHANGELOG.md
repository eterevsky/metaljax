# Changelog

What changed in each release of metaljax, newest first. Version numbers
follow jax: metaljax X.Y.Z is built and tested against jax X.Y.Z (a fourth
part, X.Y.Z.T, counts metaljax-only releases on the same jax line).
Test counts and performance per release and per alpha are in
[`PROGRESS.md`](PROGRESS.md); the model benchmark tables are in
[`docs/benchmarks.md`](docs/benchmarks.md).

## 0.12.0

**Status at release**: beta; **0.12.0** is the first final release of the jax 0.12
line. Twenty real models — LLM decode
(dense, MoE, quantized), a vision encoder, diffusion, LoRA and
full-parameter training — run end-to-end through unmodified JAX code, and
are re-measured on the binary of every final release (the table under
[benchmarks](docs/benchmarks.md), the ledgers [`models.md`](models.md) and
[`STATUS.md`](STATUS.md); test counts and performance per release and per
alpha in [`PROGRESS.md`](PROGRESS.md)). At 0.12.0, training steps beat
PyTorch's MPS backend on both training rows; decode trails the
Metal-native inference stacks (mlx-lm, llama.cpp) by 1.1–1.9×, except
model row 10 (DeepSeek-V2-Lite), which this release decodes about 2×
slower than 0.11.9 did (see *Known costs in 0.12.0*). Every
final release is gated by the pinned JAX test suite, a whole-model
correctness sweep against the CPU backend, and the model battery (0.12.0,
on jax 0.12.0.1: 99.58 % of the suite passing, 106/106); an alpha is checked
with a subset of that gate (see [`PROGRESS.md`](PROGRESS.md)). Coverage gaps remain —
unsupported constructs are declined at compile time, naming the op. If a
Metal backend ever lands upstream in the JAX ecosystem, this package will
be deprecated in its favor.

The first release for jax 0.12: it requires jax/jaxlib 0.12.0.x (tested
against 0.12.0.1) and no longer supports jax 0.11. It follows the alpha
0.12.0a1 and went through the full release gate. **Version numbers follow
jax's first three parts**: metaljax 0.12.0 is built and tested against jax
0.12.0.x, although jax itself is at 0.12.0.1. A fourth part (0.12.0.1,
0.12.0.2, …) counts metaljax's own releases on the same jax line and is
unrelated to jax's fourth part.

Measured by the release gate on this release's binary (`07ccf7b6`; macOS
27.2.1 on an M5 Max, 2026-11-26): the pinned jax 0.12.0.1 suite 29,582
passed / 126 failed (99.58 %; 0.11.9 on jax 0.11.2: 99.53 %), every
failure on the list of expected ones; `tests/` 5,930 passed / 140 xfailed
/ 0 failed; texmo correctness 106/106; texmo speed 1.18× the anchor sweep
and 1.03× 0.11.9's release sweep; on the model rows (the table in
[benchmarks](docs/benchmarks.md)), 19 of 20 rows decode or step within 3 % of 0.11.9 or
faster (rows 6 and 16 take about 12 % less time, row 8 10 % less, within
its own run-to-run spread), and row 10 about 2× slower (see *Known costs
in 0.12.0*). The alpha's numbers are in
[`PROGRESS.md`](PROGRESS.md).

**macOS 26.5 or newer; the release gate ran on macOS 27.2.1.** The wheel
is tagged `macosx_26_0_arm64`, so pip installs it only on macOS 26 and
later. The bundled MLX libraries declare macOS 26.5.2 as their minimum;
the plugin library itself declares 27.2, the macOS SDK it was built with
(as did the alpha's plugin, which ran on macOS 26.6.2). The `macosx_14_0` tag the wheels carried through 0.11.9 was wrong since
0.11.5: the plugins of 0.11.5, 0.11.6 and 0.11.9 already declare macOS
26.5 or later. The development machine (M5 Max, 128 GiB) moved from macOS
26.6.2 to 27.2.1 (26B131) on 2026-11-25, before the release gate: the
gate, and every 0.12.0 number in these notes, ran on macOS 27.2.1. On
macOS 26 the release was checked once, without the gate: on 2026-11-27 a
wheel with this release's plugin, MLX runtime and loader was installed on
a Mac mini (M4, 32 GiB, macOS 26.6.2, Python 3.13) and ran this
repository's `tests/`: 5,891 passed, the same 140 expected failures as on
the M5, and 23 skipped (20 need a C compiler that machine lacks, 3 need
16–26 GB of device memory). Two of the passes are from a second run: the
first time, with the desktop session's other programs holding most of the
32 GiB, the memory governor refused them with `RESOURCE_EXHAUSTED` (see
[known limitations](docs/limitations.md)). The jax suite, texmo and the model rows did not run
on macOS 26. The 0.11.9 numbers these notes compare with were measured
on macOS 26.6.2.

**jax 0.12**

- **The plugin is built against jax 0.12.0.1's own XLA** (PJRT C API
  0.116, StableHLO/VHLO 1.22).
- **MoE decode through `lax.ragged_dot` keeps its fast path.** jax 0.12
  spells the group starts differently and the recognizer missed it: model
  row 10 (DeepSeek-V2-Lite, in the table in [benchmarks](docs/benchmarks.md)) fell to a
  dense chain at ~1948 ms/token. Both
  spellings match now.
- **Explicit-axis meshes** (the default of jax 0.12's `jax.make_mesh`) no
  longer push argmax/argmin, sort, scatter, pooling selects and the
  generated scan kernels off their fast paths (argmax had become
  2.4–3.5× slower).
- **New jax 0.12 surface that works:** the layout API (`Format`/`Layout`,
  `device_put` into a Format, compile-option layouts; any dense
  permutation layout, tiled layouts decline by name); `jnp.int1` /
  `jnp.uint1` buffers (as on XLA:CPU, a program argument of these types
  holds at most one element); `bitcast_convert` of every f8/f6/f4 type,
  bit-exact including NaN payloads (and f8 host transfers ~25× faster);
  `jax.nn.scaled_dot_general` with mxfp8/mxfp4.
- **Host callbacks run through jax's own lowering rules**
  (`pure_callback`, `io_callback`, `jax.debug.*`, checkify), with jax's own
  messages. They need the CPU backend listed (`JAX_PLATFORMS=metal,cpu`):
  with metal alone they raise jax's own "failed to find a local CPU
  device" error, as on any accelerator (checkify's runtime errors work
  either way). A callback now gets owned, read-only copies of its
  arguments: one that kept its argument used to read recycled memory
  (`debug.callback(saved.append, x)` over 3 calls gave `[7, 7, 7]`).

**The vendored MLX moves to v0.32.4** (our fork, 32 fix branches; the
series and its notes are in `notes/patches/`):

- **Cold first calls back near 0.11.9's.** MLX v0.32.1 gave its complex
  type implicit conversions to vectors in a header that every Metal source
  MLX compiles at run time includes, and each compile took about twice as
  long: 0.12.0a1's first calls were 1.6–2.1× slower than 0.11.9's when the
  OS's cache of compiled Metal code was cold. Our fork makes those
  conversions explicit (fix branch 32); what remains is in *Known costs in
  0.12.0*.
- **Fixed: two fused kernels sharing one name ("MLX bug #8").** MLX named
  a fused kernel by a hash of its constants' texts written back to back
  with no separator (and of its input wiring, likewise), so two different
  fused graphs could get the same name and the second ran
  the first one's kernel and constants: silent wrong values (a
  scatter-add could drop elements; two of jax's sparse tests failed on
  it). Stock MLX has the bug too (`notes/mlx-fusion-bug8-2026-11.md`).
- **Also fixed with it:** `cummax` / `cummin` dropping NaN; misaligned and
  non-contiguous views (a widening bitcast of a byte slice at a misaligned
  offset read the wrong address); FFT out-of-bounds writes that corrupted
  other FFTs in the program, and FFTs of 2^20–2^24 points (INTERNAL or
  wrong values; above 2^24 a clean error); sorts of rows longer than
  ~2.09M elements; 32-bit index overflow past 2^31 elements; convolutions
  with more than 32,767 output channels or filters wider than 32,768
  taps; complex divide and power at extreme magnitudes; f16 int4
  quantized matmuls returning NaN where CPU gives 0; complex `0 ** 0.0`
  (was 0). Details: `notes/gap-vs-jax-0.12.0.1-2026-11-11.md` §3 and
  `notes/mlx-vendoring-plan.md` §7.

**Correctness fixes in the plugin**

- **Complex64 `tan` / `tanh`**: both components within 3 ULP of the
  correctly rounded value (XLA:CPU 4–5); the small component used to be off
  by up to 8.7e8 ULP, and exactly 0 from |Im z| (tan) or |Re z| (tanh)
  ≈ 8.6. The complex exp inside `sinh` / `cosh` no longer overflows to inf
  for |Re z| in (88.7, 89.4).
- **Generated scan kernels match XLA:CPU bit for bit** (silent wrong
  values before; NaN sign/payload and the zero a max/min tie returns
  follow the plugin's non-kernel path, the documented exceptions): integer and/or/xor/not ran as logical ops (a u32
  xor-carry scan answered `[1, 1, 1, 1]`), signed wrapping, max/min NaN
  propagation, bf16/f16 rounding of dots and accumulators, and view and
  index cases that read the wrong rows. Integer `x / 0`, `x % 0` and
  `INT_MIN / -1` match XLA:CPU inside and outside the kernels.
- **Outputs own their storage**, as on XLA:CPU: an output could share
  memory with a live argument (`jit(reshape)(x)` returned x's pointer), two
  outputs could overlap, and `device_put(..., may_alias=False)` returned the
  same storage. Donation deletes only the donors XLA:CPU consumes (one
  known exception: a donor that `np.asarray` has read is deleted, where CPU
  keeps it).
- **A failed evaluation no longer corrupts the next one** (its command
  buffer stayed open; a later cache clear could free buffers it used, and
  outputs came back at relative error 1.0).
- **Threads**: a thread entering the plugin for the first time while
  another evaluated could segfault or fail with INTERNAL "There is no
  Stream(gpu, N) in current thread".
- **Errors**: `compiled.as_text()` on a program holding a float6 constant
  killed the process (in XLA's exporter; XLA:CPU too) and now returns None;
  Metal's buffer cap met by a compile or an argument conversion, and MLX
  allocation failures that survive the recovery steps, are
  `RESOURCE_EXHAUSTED` (were INTERNAL). Since the alpha, a refusal by
  Metal (its buffer cap, an allocation, a command queue or a shared event
  it will not make) is `RESOURCE_EXHAUSTED` at every entry point: a host
  transfer, a host read, a device copy, a compile, a thread's first use of
  the plugin and a program's first call raise it as `JaxRuntimeError`, a
  steady jit call as `ValueError` (jax's dispatch raises that for any
  failed execute). Before, these were a bare `RuntimeError` or
  `ValueError` with MLX's own text (a compile on a fresh thread:
  INTERNAL), and a refused transfer leaked its staging block.

**Memory**

- **Host transfers stage through the plugin's own pool.** Through the
  alpha a transfer's staging block (which becomes the device array's
  storage) came from malloc, and macOS's allocator keeps freed blocks of
  2 MiB to 4 GiB cached inside the process, where the memory governor
  counted them but could not give them back: near a memory line it
  refused work that fit (under a budget 2,560 MB above the process's
  starting footprint, after a 2 GB array was put and deleted, the next
  2 GB put was refused). Blocks of 2 MiB or more now come from the
  plugin's own pool, which the governor counts and empties at its hard
  line; the pool also unmaps a block unused for 10 s, and everything on
  the system's memory-pressure notification. `METALJAX_STAGE_POOL_MB`
  (4096) bounds what it keeps; `0` turns it off (malloc as before). Its
  costs are under *Known costs in 0.12.0*.
- **The memory governor reads free memory correctly on macOS 27.** From
  macOS 27 the kernel counter the governor read for free pages covers the
  global free queue only; the per-CPU free queues and, on chips with
  memory tagging such as the M5, four kinds of free tag-storage pages are
  counted elsewhere. The governor therefore saw the machine 0.4–1.9 GB
  fuller than it was, and refused or paced work that much early (the
  plugin's own ingest test failed three checks on macOS 27.2.1). It now
  adds the kernel's free terms; on macOS 26 it reads as before.
  `METALJAX_MEM_FREE_SYSCTLS` replaces the list of counters, for a kernel
  that splits its free count differently. Not yet run on a Mac without
  memory tagging on macOS 27 (the M1–M4 list is inferred); on macOS 26
  it ran this repository's tests once, on an M4 (above).

**Faster, or newly compiling**

- **Pooling without a size cap.** `lax.reduce_window` (max / average
  pooling and their gradients) refused to compile once output × window
  elements passed 2e8 — a ResNet stem 3×3/2 max pool on 112×112×64 past
  batch 110. Such programs now compile (tested to batch 8192) and match
  XLA:CPU. Below the old cap, compiled and warm: stem max-pool JVP 96.0 →
  2.75 ms, its gradient 97.9 → 7.4 ms, a small CNN training step 11.5 →
  4.3 ms. Negative window padding works.
- **`jnp.linalg.solve` / `inv` 4–35× faster**: every LU except a 1×1 f32 / c64
  matrix runs on the host (Accelerate), at n = 100 9.5 → 0.34 ms, at n = 1000 104 → 3.0 ms, and
  solve / inv / slogdet inside `jax.shard_map` no longer raise TypeError. A
  single small solve stays 8–180× slower than XLA:CPU (the GPU round trip).
- **`jnp.argmax` / `argmin`** take 0.58–0.95× of their time before the MLX
  update: MLX's arg reductions now apply XLA's NaN rule themselves (the
  first NaN wins), so the plugin's extra pass over the data is gone.
- **Host → device transfers** of dense or row-contiguous arrays are
  memcpys: a 4 MB f32 `device_put` 2328 → 137 µs. The
  memory governor now reads the
  machine's page counts live, so a fast load no longer runs hundreds of
  megabytes past its limits (processes sharing one ceiling can still pass
  it by one allowance each, about 0.2 GB for two).

**Known costs in 0.12.0.** The first five are what the release gate
found or what changed since the alpha; the rest were measured for the
alpha and no later change touched them. Unless a bullet says "not
measured" or names another comparison, each cost was measured against the
build before its change:

- **model row 10 (DeepSeek-V2-Lite through MaxText) decodes about 2×
  slower than in 0.11.9**, a regression: 42.3 and 40.8 ms/token in the
  gate's two complete runs, against 20.3 at 0.11.9. The cause is known: jax 0.12
  inlines `lax.scan` bodies into the program, XLA then moves their
  constants out of the loop, and the plugin's constant folding stops at
  the loop boundary, so MaxText's rotary-embedding table (40 MiB, built
  from `jnp.arange`) is rebuilt in every layer loop on every call: 220
  more kernel launches and about 19.5 ms more GPU time per decode step. A
  fix is drafted (not yet reviewed, nor measured on this row); it is not
  in this release, and treating this regression is planned shortly after
  it. Other
  programs whose scan bodies compute large tables from constants may pay
  the same way (not measured). The row's checkpoint load also peaks
  higher than at 0.11.9 (91–107 GiB on this 128 GiB machine, against
  83–87 GiB), and the benchmark harness's own memory guard (not the
  plugin) stopped 4 of its 6 runs in the gate during the load: the cell in
  the table got a number in 2 of 3 runs, its variant with the random-key
  split moved out of the timed loop in none of 3;
- **on macOS 27, the first run of a program after the plugin binary
  changes is slower**, in the steady state too, not only at its first
  call: in the gate, model row 15 decoded at 347.0 ms/token on its first
  run and 266.0 on a second run at the end of the gate, about an hour
  later, row 21 at 154.4 and 141.9, row 8 at 24.6 and 21.2 (the table has
  the second readings; 0.11.9: 265.5, 142.6 and 23.5). The first release candidate's gate showed the same on the
  same three rows. The cause is not established; the system's caches of
  compiled GPU code are the likely place. Measure twice after installing
  or upgrading;
- **peak memory of the two MaxText model rows grew**: row 15 peaked at
  64 and 80 GiB in the gate's two runs, against 53 GiB at 0.11.9, and
  row 10 at 91–107 GiB against 83–87 (the other big-memory rows, 3, 7, 8,
  9, 12, 17 and 21, are within 2 GiB of 0.11.9). Measured on macOS
  26.6.2, most of row 15's extra memory, and what row 10 holds while it
  decodes, is the loader's own freed host arrays, kept by macOS's
  allocator (see [known limitations](docs/limitations.md)); the staging pool adds to it,
  because its blocks do not reuse what the loader freed (row 15 held about
  12 GiB more with the pool than without it);
- the staging pool (new since the alpha): a working set of host transfers
  put and deleted over and over that is larger than the pool's 4096 MB
  cap re-maps its blocks (six 1 GB arrays put and deleted per round: 91.9
  → 160.6 ms, 1.75×; at parity with `METALJAX_STAGE_POOL_MB=8192`), and a
  put of a pooled size more than 10 s after its block was last used maps
  a fresh block (about +33 ms per GB on that put);
- first calls and cold start: in the release gate, a process's first
  calls took longer than in 0.11.9's gate: model row 18's (LoRA) first
  training step 6.89 s against 5.44 s (+27 %), row 2's warm-up (compile
  and first calls) 7.37 against 6.07 s (+21 %), row 4's 3.44 against
  2.66 s, and texmo's first
  calls 1.108× as long in geometric mean over 223 configurations. These
  compare two gates on different macOS versions (27.2.1 against 26.6.2),
  so the OS's share is not separated. Measured before the gate, on macOS
  26.6.2 against the 0.11.9 plugin in fresh processes with every compile
  forced cold (the case where a process's GPU kernels are not in the OS's
  cache of compiled Metal code, for instance the first run after
  installing or upgrading): each library compiles about 11 ms slower than
  on 0.11.9's MLX, which added about +0.6 s (9.5 %) to row 18's first
  step, +0.64 s (10 %) to row 2's first call and 1.034× to texmo's first
  calls (over 51 configurations); warm, there was no difference;
- signed integer `//` and `%`: 1.30–1.38× in a chain (MLX's
  `floor_divide` now floors; the plugin restores XLA's truncation); fused
  integer divide / remainder index math 1.16–1.37× (the `x / 0` rules);
- one of the 223 configurations of texmo's speed sweep
  (`bits.4.oh+bp|rnn.32.gelu-rnn.16.gelu-split.add(dense.16.gelu-rmsnorm, pass)`:
  two recurrent layers and a residual dense + RMSNorm branch; fp32, batch
  32, length 256) takes 6 % longer per step than in 0.11.9's release sweep
  in the release gate (1.01 against 0.95 ms; 7 % in both sweeps of the
  alpha; 0.11.9's sweep ran on jax 0.11.2 and macOS 26.6.2); the sweep as
  a whole is 1.03× faster than 0.11.9's;
- max-pool gradients / JVPs with a window dimension past 64: 1.03–1.11×
  (on the new MLX the window copy also replaces NaNs, to keep 0.11.9's
  rule that a NaN never wins the pick); a global 112×112 pool varies
  between processes on every build and read 1.07–1.19× in one battery,
  0.72–0.74× in another; peak memory unchanged;
- pooling: float sums over windows of more than 64 elements add in a
  different order (f32 within 3.5e-7 of XLA:CPU, 1.1e-6 on 31×31; 16-bit
  sums and products differ from 0.11.9's bits within the f16 tolerance); a
  max-pool gradient past 2e8 window elements with a window dimension over
  64 runs op by op in slabs, outside the compiled graph; past
  the old size cap, the memory governor does not count a compiled pooling
  fold's temporary (about 1.5× its inputs), and two such shapes run slower
  than XLA:CPU (a VGG 2×2/2 forward 1.9×, a global 7×7 average-pool
  gradient 7.8×);
- complex `tanh` inside a compiled loop body or fused chain: 1.3–4× (the
  new kernel does not fuse; 4× at 1e7 elements per step), and on its own
  1.0–1.2× up to 1e6 elements, 1.03–1.88× at 1e7; complex `sinh` /
  `cosh` 1.19× at 1e7 elements; complex `tan` got 3–5× faster;
- host callbacks: about twice the per-call overhead (16.5 → 32 µs; XLA:CPU
  17), and large operands pay one copy, as on XLA:CPU (16 MiB: 20 → 326 µs;
  CPU 318);
- copies the no-alias contract requires, as XLA:CPU makes them: a view of
  a live argument returned as an output (texmo's eager chunk feed: ~210 µs
  per 16 MB feed, +8 to +30 % of the feed); `device_put` into
  `pinned_host`, or with `may_alias=False`, copies (~200 GB/s warm). A
  view of an argument whose donation jax found unusable is now a copy, as
  on XLA:CPU (more memory for that pattern). Not measured: the first
  donation of a `device_put` buffer copies once;
- bf16 recurrent scan kernels: +1.5–2.5 % on about half of the bf16
  recurrent rows of texmo's sweeps (the exact accumulation); a few unusual
  scan-body spellings that ran wrong inside a generated kernel now run
  correctly outside it, 1.4–23× slower (none in texmo's loops);
- in a multi-threaded process, other threads' executes and transfers wait
  while a program compiles (not measured);
- host linear algebra: `eigh` of many small matrices 1.004–1.014× (the
  shared host path); a host linalg call inside a loop body costs one round
  trip (~0.4 ms) per step; the triangular solve's new direct BLAS path rounds
  differently from XLA:CPU for some flag combinations (8 of 64 complex64
  cases, worst 2.6e-7 relative);
- a failing execute +74 µs (+13.6 %: its command buffer is now committed
  and waited for); donated identities (LoRA-shaped) up to ~1.3 %; a
  3,000-piece `unravel_pytree` +1.9 % (median);
- after a reduce that now folds away as on XLA:CPU (for instance one whose
  result has as many elements as its operand), `max(0, ·)`,
  `clip(·, 0, 1)` and `y * (y > 0)` can differ from XLA:CPU at a signed
  zero where 0.11.9 matched it (23 of 20,236 test programs compared bit
  for bit with XLA:CPU; the fold's own output matches XLA:CPU);
- artifacts exported with this version that use `lu_solve` do not run on
  an older plugin.

**What the release gate ran, what it did not, and what is deferred**

- Ran, on this release's binary, on macOS 27.2.1: this repository's
  `tests/`, the plugin's two contract suites (`execute_test.py`,
  `ingest_test.py`), the plugin's C++ tests (8 of 8 passed; bazel took
  four of the results from its cache, from an earlier run with identical
  inputs, rather than running them again), the pinned jax 0.12.0.1 test suite, texmo's
  whole-model correctness sweep (106 configurations) and its
  223-configuration performance sweep, all 20 rows of the model table
  (ten of them also on the CPU backend, six of those with the generated
  tokens compared one by one), the big-memory rows that check for a clean
  out-of-memory error instead of a machine crash, and the buffer tests at
  Metal's real resource limit. On the project owner's instruction the
  gate ran in order of risk (the test suites and the main model rows
  first, then the big-memory rows from the least to the most memory, then
  the real-limit tests, and last the second runs of rows 8, 15 and 21),
  where the release procedure starts with the real-limit tests.
- Not run: row 20 (left the suite at 0.11.9, see [benchmarks](docs/benchmarks.md)); the other
  frameworks' cells of the comparison (mlx-lm, llama.cpp, torch-MPS),
  which are from earlier runs; the release gate on macOS 26 (only this
  repository's `tests/` ran there, on an M4). Not part of
  the release gate: texmo's bf16 speed sweep, the `jax.export` harness
  sweep and the model-sized Metal command-buffer canaries.
- Deferred past 0.12.0, judged minor. The upstream jax tests known to
  touch them fail as expected or skip on Metal: the user XLA transform
  fails 4 `xla_transform_test` ids, on the expected-failure list; the
  duplicate-index set fails one `state_test` case once `hypothesis` is
  installed (the gate's venv lacks it, so the file is listed as a
  collection error, as on CPU); the compilation cache, QR with pivoting
  and `spsolve` tests skip on Metal (the compilation-cache tests also end
  in teardown errors, which are on the expected-failure list). The items:
  `x.at[idx].set(v)` with duplicate indices picks a different winner from
  call to call (XLA:CPU: the last); the persistent compilation cache
  (`jax_compilation_cache_dir`) silently does nothing; no lowering for QR
  with column pivoting or `sparse.linalg.spsolve`; `dynamic_slice` /
  `dynamic_update_slice` with a uint32 start ≥ 2^31 use row 0 (CPU: the
  last row); `jax.scipy.linalg.sqrtm` ~1000× slower than CPU; registering
  a user XLA transform (HLO pass) raises; under jit, `(x + 1) > x` on a
  signed integer at its maximum folds to True;
  `x * mask.astype(jnp.float32)` gives NaN where the mask hides an inf/NaN
  (XLA:CPU's simplifier turns it into a select, so CPU gives 0 under jit;
  write `jnp.where(mask, x, 0)`); max-pool gradients / JVPs over windows
  that hold a NaN do not always equal XLA:CPU's (since 0.11.9 they moved
  closer to it overall; one case moved away: with a window dimension past
  64, the JVP of a window that starts with a -inf, holds a NaN and holds
  nothing above -inf is 0, where 0.11.9 and XLA:CPU return a tangent of
  the window).

## 0.11.9

- **Training loops no longer hold many steps' worth of memory at once.** A
  counted loop (a `lax.scan` over training steps) used to decide how much
  work to queue ahead of the GPU by op count alone, and MLX allocates every
  intermediate when work is queued — so a 10k-weight recurrent LM's
  256-step training chunk briefly held 5 GB for a 0.3 GB working set and
  died with `RESOURCE_EXHAUSTED` on a busy 32 GB machine. Loops now measure
  what each queued step holds and keep at most `METALJAX_LOOP_INFLIGHT_MB`
  (1 GB) in flight, waiting on the oldest step so the GPU stays busy: that
  chunk now peaks at 1.1 GB and runs ~17 % faster (the old cadence drained
  the GPU at every sync), and texmo's own multi-model training loop peaks
  at 4.9 GB instead of 8.5.
- **The memory governor gives back its own cache before it gives up.**
  Past a hard line it now waits for in-flight GPU work to finish and clears
  MLX's buffer cache, at the start of the stall and on every tick of it,
  instead of once and rate-limited; a refusal now says how much of what the
  process holds is live arrays and how much is cache.
  Details: [`notes/loop-inflight-window-2026-09.md`](notes/loop-inflight-window-2026-09.md).

## 0.11.8

- **jax 0.11.2.** The pinned release (and its test suite) moved from jax
  0.11.0 to 0.11.2; the plugin keeps working with 0.11.0/0.11.1. Moving
  surfaced a **silent-wrongness bug fixed in this release**: floating-point
  `lax.rem` / `jnp.fmod` was inexact on every earlier release (up to 1 ULP of
  the dividend in f32, large errors in bf16, and overflow to inf in f16); it
  is now bit-exact against the CPU backend. Also new: `int2`/`uint2` (and
  sub-byte integer conversions now saturate like jax-CPU), and
  `with_layout_constraint` is accepted. Note jax 0.11.2 itself refuses
  bf16/f16 linear algebra at trace time. The plugin now builds against
  jax 0.11.2's own XLA commit (PJRT C API 0.115, StableHLO/VHLO 1.20, so
  jaxlib no longer downgrades programs to an older VHLO for it); jaxlib
  0.11.0 still loads it. Details: `notes/jax-0.11.2-pin.md`.
- **Integer shifts, popcnt and clz match XLA bit for bit** (a
  silent-wrongness fix): `lax.shift_right_arithmetic` on unsigned integers
  ran as a logical shift, negative or very large shift amounts escaped the
  saturation guard into Metal's mod-width shift, and the emulated
  2/4-bit integers shifted and counted their 8-bit storage. All are now
  exact against the CPU backend.
- **Precision default.** `METALJAX_MATMUL_PRECISION=high` is now the
  shipped default: f32 GEMM/attention stay **off** the M5's neural
  accelerators (exact, the pinned ~1e-6-vs-f64 class), while bf16/f16 and
  quantized matmuls use them — what mlx-lm and torch-MPS do. `highest`
  pins the pre-accelerator arch for every dtype; `default` is MLX's own
  (accelerator f32, ~8e-4). f32 is never silently degraded.
- **Decode and MoE work.** A ragged decode form for the MoE expert
  dispatch (a direct `gather_mm` over sorted expert ids); stacked sibling
  packs (several stacked per-layer dots reading one activation become one
  `gather_mm` over their `[L, K, N]` views concatenated on the free axis);
  projection packs (sibling decode projections over one activation become
  one dot over concatenated weights); the rotate-half rope as one fused
  kernel over a reversed pair view; submit-ahead pipelining of dynamic
  `while` loops; the KV cache written in place; chunk boundaries donating
  their carries; loop-position specialization (one compiled body per chunk
  with the loop position folded into its dynamic slice starts, now on by
  default). In the vendored MLX fork: empty command buffers skipped in
  `gpu::finalize`, and a transient-only byte cadence (opt-in, off by
  default).
- **Recognizer coverage**: a fused gated-delta-net decode step; the norm
  recognizer covers keras-hub's Qwen3.5/gemma4 and flax-NNX spellings;
  fused attention on the keras MoE rows (sinks, chained masks) and on
  multi-span GQA decode.
- **keras-hub's Gemma4 int4 models are numerically broken upstream.** The
  Gemma4 decoder block's "HOTFIX" multiplies activations by the raw
  unpacked int4 codes, scale unapplied, so every backend decoded one
  repeated token; every row-13 cell through 0.11.7 was timing that broken
  graph. The benchmark harness now routes the int4 FFN through the
  quantized layers and gathers embedding rows before unpacking
  (`scripts/model_bench/int4_fix.py`). Write-up:
  [`notes/keras-hub-gemma4-int4-hotfix-issue.md`](notes/keras-hub-gemma4-int4-hotfix-issue.md).
- **Two msl_scan silent-wrongness fixes**: a value that is one scalar per
  lane is not a register vector (it was broadcast over a whole row of the
  buffer), and only the proven induction variable is a loop counter —
  every other scalar carry is now classified by what the body does with it
  (invariant carries pass through; stepped ones become kernel state).
  Both are described in `CLAUDE.md` and in their commits; no shipped
  number or token stream moved.
- **New comparator targets** in the ledgers: mlx-lm on a local bf16
  Mixtral 8×7B conversion (row 12), mlx-lm's own 4-bit quantization of
  gemma4-E2B (row 13), and a torch-MPS full AdamW train step at MaxText's
  defaults (row 19).

## Earlier releases

Releases before 0.11.8 have no changelog section. Their test counts and
performance are rows of [`PROGRESS.md`](PROGRESS.md); the git tags
(`v0.2.0` ... `v0.11.7`) carry the README of each release.
