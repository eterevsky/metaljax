# complex64 tan / tanh: the small component (2026-11-11)

Gap review 2026-11-11 (section 3.3): complex64 `jnp.tan` / `jnp.tanh` lost
the relative accuracy of their SMALL component once |Im z| (tan) or |Re z|
(tanh) passed ~2, and returned exactly 0 for it from ~8.6; XLA:CPU stays
within 3-5 ULP. Oleg (2026-11-11): "tan -- let's fix". Fixed in the plugin's
lowering (the MLX fork is frozen until its rebase); fork patches can follow.

Evidence and every number below: `~/.cache/metaljax-bench/logs/jax0120/ctan/`
(round 1: `sweep/`, `probes/`, `cost/`, `pytest/`, `gates/`, `upstream-*`;
the first review's 5.2M-point set and probes: `review1-accuracy/`,
`review1-regression/`; round 2: `round2/`; the second review:
`review2-accuracy/`, `review2-regression/`; round 3: `round3/`). BEFORE =
main fdc702f (`frozen-j012-merge12-0a7110e4.dylib`). FIX = this change,
`frozen-j012-ctan-fix13-72ffe436.dylib` (the staged tree builds
byte-identical to it). FIX3 = round 1's arm
(`frozen-j012-ctan-fix3-2c5d1755.dylib`). FIX11 = round 2's arm, the kernel
with the GPU's own `metal::precise` cos / sin
(`frozen-j012-ctan-fix11-0a9fba1d.dylib`). Intermediate arms, all frozen as
`frozen-j012-ctan-fix<N>-*.dylib`:
- FIX4: mx::expm1, a dead end.
- FIX5 / FIX6: `expm1_accurate` with the -0 bug, then with the `%.7g`
  constant bug.
- FIX7: the non-fma j = 0 arm.
- FIX8 / FIX9: the fused-op composition, accurate but 17x slower (FIX9 is
  FIX8 with pow(2, n) instead of a bitcast).
- FIX10: the one-kernel version; FIX11 = FIX10 plus the
  METALJAX_CTANH_KERNEL test knob.
- FIX12 (round 3): the kernel's own sin / cos, rounded to f32 (still 5 ULP
  at one point: see "sin / cos" below). FIX13 = FIX12 with hi + lo sin / cos
  and corrected quotients: the final arm.

## Why MLX's kernel loses it

`mlx/backend/metal/kernels/unary_ops.h` `Tanh::operator()(complex64_t)`:

    tanh_a = precise::tanh(re); tan_b = precise::tan(im); t1 = tanh_a * tan_b
    return {(tanh_a + tan_b * t1) / (1 + t1^2), (tan_b - tanh_a * t1) / (1 + t1^2)}

The imaginary part is tan b (1 - tanh^2 a) / (1 + t1^2), formed as
`tan_b - tanh_a * (tanh_a * tan_b)`: a subtraction of two nearly equal
numbers once tanh a rounds toward 1. The relative error grows like
1/(1 - tanh^2 a) ~ e^(2|a|)/4 (8 ULP at |a| ~ 2, millions by |a| ~ 6), and
from |a| ~ 9.01, where tanh a == 1.0f, the result is exactly 0 whatever its
true value (4 sin b cos b e^(-2|a|), normal down to |a| ~ 44). `Tan` is the
same formula with the roles of the parts swapped. A fork patch: replace both
bodies with the formulation below -- with a CORRECT expm1 (see "expm1"),
which MLX's own `expm1f` is not.

## Algorithm (runtime/ops_elementwise.cc `complex_tanh`; fallback dtypes.cc `ctanh_parts`)

XLA:CPU's own (`xla/service/elemental_ir_emitter.cc`, `EmitComplexUnaryOp`
kTanh; kTan rotates it: tan z = -i tanh(iz), iz = (-Im z, Re z)):

    tanh(a+ib) = (e1 - e2 + i 4 sin b cos b) / (-e1 e2 + 4 cos^2 b),
    e1 = expm1(2a), e2 = expm1(-2a)

- expm1 differences: no cancellation near a = 0; -e1 e2 = 2cosh 2a - 2 and
  4cos^2 b = 2 + 2cos 2b: no cancellation where the denominator nears 0.
- once -e1 e2 overflows (|a| > ~44.4), the real part is its limit
  copysign(1, a) and the imaginary part 4 sin b cos b / inf a zero signed
  like sin 2b -- tanh(1000+1j) = (1, +0), tanh(1000+2j) = (1, -0), never NaN.
- XLA's selects for the non-finite inputs: real NaN where sin 2b is NaN and
  a is finite; imaginary +0 where b == 0 or (a infinite and sin 2b NaN).
- e1 and e2 come from a correct Juffa expm1 (below), ~1 ULP. sin / cos are
  the kernel's own (below), not the GPU's: `metal::precise::cos / sin` are
  2-3 ULP where XLA:CPU's are 0-1, and that was the whole residual of
  round 2 (up to 7 ULP).

**One kernel.** As an mx::compile composition of real ops, the formula
(about 60 ops with an accurate expm1) splits into several fused kernels.
Each of them streams the whole array, which made complex tanh 17x slower
than MLX's one kernel at 1e7 elements (arm FIX8: 7.5 vs 0.44 ms).
`round2/probes/ctanh_time.cc` times the composition alone in mx::compile at
1e7 elements (`round2/ctime.txt`):

| composition | ms |
|---|---|
| MLX's `mx::tanh` kernel | 0.45 |
| round 1's expm1, without the complex re-assembly | 3.1 |
| round 1's expm1, with `make_complex` | 4.5 |
| the accurate expm1, without / with `make_complex` | 6.2 / 7.6 |

The re-assembly is part of the cost (~1.4 ms), but the split composition is
most of it. So complex tan and tanh are now a `mx::fast::metal_kernel` of
their own, `mjn_ctanh` / `mjn_ctan`. They use the same arithmetic in one
pass, with explicit fma, `metal::precise` divide and their own sin / cos
(`mjn_sincos`). Custom
kernels build with MathModeSafe, MLX's CompileOptions default, so no
fast-math rewrite applies.
- **Proof:** like the float-remainder kernel, it is built and proven once
  at lowering, outside any trace: values against std::tanh in double within
  4 ULP, special values bit for bit, at both operand sizes (`constant` /
  `device` binding).
- **Fallback:** if the proof fails, if the operand has zero elements or
  more than 2^31, or with METALJAX_CTANH_KERNEL=0, the same formula runs as
  fused ops (`ctanh_parts`, with `expm1_accurate`).
- **Tests:** both arms hold the bounds (`test_kernel_and_fused_fallback`).
- **Not fused:** it is one dispatch that does not fuse with its neighbours.
  That is the cost of the design inside compiled loop bodies (see Cost);
  the MLX-side fix that removes it is to put the same body into MLX's
  complex `Tanh` / `Tan` functors (fork patch (b)), which mx::compile fuses.

### sin / cos: the GPU's are not good enough here

Round 2's kernel took `metal::precise::cos / sin`: 2-3 ULP at every
argument size, CPU's 0-1 (`review1-accuracy/cos_probe.txt`). The
mechanism by which that reaches the result (corrected after the second
review): squaring cos b doubles its RELATIVE error at every b, and the
error reaches the result wherever 4 cos^2 b dominates the denominator
-e1 e2 + 4 cos^2 b -- that is, at small |a| (|a| < ~0.4: -e1 e2 ~ 4a^2), for
ANY b, not only next to the poles b = k pi/2. The second review's 4.18M-point
sweep of FIX11 had 1645 components over max(4, CPU + 2); 420 / 904 tanh.re
and 275 / 436 tan.im of them with |cos b| and |sin b| both > 0.2, a third
with |b| < 100 (`review2-accuracy/out/excess_by_b.txt`,
`excess_not_near_poles.txt`; e.g. tan(-2.4290354+0.30508435j).im 6 ULP, CPU
1; tanh(0.0015339182-8.645535j).im 6 ULP, CPU 0). Round 2's "96 % at
|b| >= 100 next to k pi/2" was an artifact of its own point set (67 % of it
pi/2 neighbours).

`mjn_sincos` (ops_elementwise.cc):
- **Reduction:** |b| <= pi/4 is used as is. Above, Payne-Hanek: |b| = m 2^E
  (m a 24-bit integer); bits of 2/pi at positions <= E-2 contribute
  multiples of 4 to |b| 2/pi, so the 96 bits from position E-1 (three
  shifted words of a 12-word table) times m, in 64-bit integer arithmetic,
  give the quadrant mod 4 and a 94-bit fraction. Its top 64 bits, rounded
  to the nearest quadrant, become r = f pi/2 as hi + lo (double-float with
  fma, pi/2 split in two floats). One code path for every finite f32 b, no
  Cody-Waite range limit.
- **Polynomials:** Taylor through r^9 (sin) / r^8 (cos) on [-pi/4, pi/4];
  sin carries the lo tail as lo (1 - r^2/2), cos is 1 - r^2/2 evaluated
  exactly (r^2 as s + se by fma, 1 - s/2 with its rounding error recovered)
  plus s^2 P(s) - r lo.
- **Results as hi + lo.** An f32 emulation of the reduction and
  polynomials (`round3/probes/emu_sincos.py`, `test_emu_sincos.py`) is
  faithful (<= 1 ULP, ~1-2 % of points off by one) over |b| up to 3e38
  and next to k pi/2 for k up to 3e8, and with the kernel's formula
  (`round3/probes/emulate_own.py`) it leaves 0 of the second review's 1645
  excess components. But the GPU arm with sin / cos ROUNDED to f32 (FIX12)
  still had one: tanh(0.01648052-60.709187j).re 5 ULP (CPU 1) -- cos b
  1 ULP off, doubled, at a result just below a binade edge (0.0599 <
  1/16), where 2 x 0.5 ULP of relative error is 4-5 ULP of the result. Even
  a correctly rounded cos would be exposed to that. So sin / cos come out
  as hi + lo (~0.1 ULP), 4 sin b cos b and 4 cos^2 b are formed in
  double-float, the denominator's sum is two-summed, and each quotient is
  corrected once (q + (n - q d - q d_lo) / d) -- skipped where q is 0
  (signed zeros) or the correction is not finite (inf / NaN operands).

### expm1: neither expm1 at hand was accurate

XLA:CPU computes e1, e2 with a true expm1.

- Round 1 used the plugin's `expm1_f32` (MLX's expm1 for |x| < 0.25,
  exp(x) - 1 above). Its exp - 1 arm is 3-4 ULP on 0.25 <= |x| < 3 (CPU 1),
  and that showed in tan / tanh: up to 7-8 ULP in the band |a| in
  [0.125, 1.5), e.g. tanh(0.12500004+4.712389j).im 7 ULP, CPU 0.
- The first review suggested `mx::expm1` itself, believing its kernel
  (Norbert Juffa's `expm1f.h`, "max 0.997 ULP") to be accurate. Measured
  directly on the GPU (`round2/probes/mx_expm1.cc`, 400k points per band
  vs double expm1, `round2/mx_expm1.txt`), it is 1 ULP only for
  |x| < ~0.35 and then 10-3068 ULP: 72 at x = 0.40, 102 at 2.83, 336 at
  9.7, 1366 at 39.5, 3068 at 88.72, up to 35 for negative x. **MLX's copy of
  Juffa's code drops the second Cody-Waite term of the ln 2 reduction**
  (`f = fmaf(j, -1.42860677e-6f, f)`), so the reduced argument is off by
  j * 1.4e-6. This is an MLX bug for the fork (one line), and it reaches
  every `mx.expm1` user. The arm built on it (FIX4) made tanh / tan worse
  (up to 8.4e6 ULP; `round2/attrib-fix4.txt`) and was dropped.

The kernel's `mjn_expm1` is Juffa's code with that term restored (fma
available). The fallback's `expm1_accurate` is Juffa's algorithm from real
mx ops, with the missing term and without fma: ln2_hi has 15 significant bits, so j * ln2_hi is exact
for |j| <= 128. On the j = 0 arm (|x| < ~0.35) it uses MLX's own expm1,
which is correct there. MLX's fma polynomial is also correctly rounded a
little more often than a non-fma one (`round2/mx_expm1_compiled_j0poly_v3.txt`),
and that matters near tanh's poles: arm FIX7, which had the non-fma
polynomial on j = 0, had 3468 vs 292 components over CPU + 2 in one band
(`round2/diff37.txt`).

Two traps found on the way:
- The reduction's -0 - (-0) is +0. A select keeps expm1(-0) = -0, so
  tanh(-0 + iy).re stays -0.
- **mx::compile bakes rank-0 constants as `%.7g` literals.** ln2_hi =
  0.693145751953125 bakes as 0.6931458. The COMPILED expm1 was therefore
  64-128 ULP off at x ~ 30-88 (arm FIX6), while the eager one was 1 ULP.
  Constants that `%.7g` does not round-trip now ride in one-element
  buffers reshaped to rank 0, the lowering's own rank-0 rule (ops_shape.cc
  kConstant).

Measured on the GPU, eager and inside mx::compile
(`round2/mx_expm1_{eager,compiled}_v3.txt`): at most 1 ULP in every band
from -88 to 88.7. It overflows at the right place, and expm1(+-0, +-inf,
NaN) are C99's.

## Accuracy

Componentwise ULP vs mpmath, with each component correctly rounded to f32.
- **Normal class:** no subnormal input component, and a reference component
  that is 0 or normal.
- **Subnormal class:** Metal flushes these. They are counted apart and did
  not move (identical maxima on every arm).
- **"Excess":** a component where Metal's error is above max(4, CPU + 2).

Two independent point sets:
- the first review's (`review1-accuracy/points.py`), 5.2M points: 1.2M
  log-uniform random, 400k in the |a| band [0.125, 3), a +-24 ULP seam set
  around |a| = 0.125, 3.5M next to k pi/2 for k up to 2e8, 1156 specials;
- the second review's (`review2-accuracy/probes/points.py`), 4.18M points:
  log-uniform over the whole range and over 1e-6..200, a uniform square,
  the expm1 seams, the e1 > 2^126 strip, specials (with jvp / vjp / second
  derivatives on every 10th point).

FIX = `round3/out_FIX13.npz` and `round3/res_FIX13.npz`; tables
`round3/table-fix13-r1.txt`, `round3/r2/table-fix13.txt`.

| normal class | tanh re / im max | tan re / im max | p99 | excess (all four) |
|---|---|---|---|---|
| XLA:CPU, 5.2M set | 4 / 4 | 4 / 5 | 1-2 | -- |
| BEFORE, 5.2M set | 8.1e6 / 8.7e8 | 8.7e8 / 7.9e6 | up to 8.4e8 | 44,337 / 995,225 / 441,855 / 3,939 > 4 ULP |
| FIX3 (round 1), 5.2M | 7 / 7 | 6 / 7 | 2-3 | 1791 / 310 / 135 / 117 |
| FIX11 (round 2), 5.2M | 7 / 5 | 6 / 6 | 2-3 | 1766 / 92 / 32 / 110 |
| **FIX, 5.2M set** | **3 / 3** | **2 / 3** | 1 | **0 / 0 / 0 / 0** |
| XLA:CPU, 4.18M set | 4 / 5 | 4 / 5 | -- | -- |
| FIX11, 4.18M set | 7 / 6 | 6 / 6 | -- | 904 / 220 / 85 / 436 |
| **FIX, 4.18M set** | **3 / 3** | **3 / 3** | p99.99 2 | **0 / 0 / 0 / 0** |

- FIX vs XLA:CPU directly: at most 5 ULP (p99 1-2) on both sets; CPU itself
  is 4-5 from the correctly rounded value.
- No inf/NaN anywhere the reference is finite; tan(z) == rotate(tanh(iz))
  bit for bit.
- On the committed tables (`round3/tables-fix13.txt`): FIX 2 on every
  table and component, XLA:CPU <= 3, FIX11 up to 7.
- Round 1's 35k grid (`probes/grid.py`) was not re-run on FIX; its
  numbers below (ops table) are FIX3's. The committed coarse grid table
  (`tests/data/complex_tanh_ref.txt`) measures FIX 2 / 2 / 2 / 2.

**Attribution of round 2's residual.** `round2/probes/attrib.py` and the
second review's `review2-accuracy/probes/emulate.py` emulate the formula in
IEEE f32: with correctly rounded expm1, cos and sin it has zero excess; with
Metal's own cos / sin values it reproduces 1599 of FIX11's 1645 excess
components bit for bit. The kernel's own sin / cos in that emulation
(`round3/probes/emulate_own.py`, `round3/emulate_own.txt`) also give 0. On
the GPU, rounded own sin / cos (FIX12) left one component (5 ULP at a
binade edge, above), and hi + lo sin / cos (FIX) none, with a lower maximum
than XLA:CPU's.

**Bound: 3 ULP vs correctly rounded, 5 vs XLA:CPU** (measured on 9.4M
points). The tests enforce KERNEL_BOUND = 3 on four committed tables
(measured 2 everywhere; XLA:CPU <= 3), including a new small-|a| table
(`complex_tanh_ref_small.txt`: the second review's worst points, the 5-ULP
FIX12 point, and 600 random small-|a| rows at every scale of b).

The fused fallback (`ctanh_parts`, an unproven kernel or
METALJAX_CTANH_KERNEL=0) keeps MLX's `mx::sin` / `mx::cos`, i.e. the GPU's:
on the committed tables it measures grid 3, band 6, pi2 7, small 7
(`round3/tables-fix13.txt`, arm FB13) and is held to those +1. It is the
safety net for a kernel that fails its proof, which has not happened.

Special values: FIX equals XLA:CPU bit for bit at all special points
(+-0, +-inf, NaN in each component, crossed with 1, -1, 2.5, 100), except
the sign of computed NaNs (GPU behaviour); identical to FIX11 at all 152
non-finite inputs of the second review's set (`round3/r2/specials_nonfinite.txt`).
Finite points of the special sets moved by at most 1 ULP
(`round3/r2/specials-fix13.txt`). Changed from BEFORE (all now
equal CPU and C99, except the last item):
- tanh(+-inf +- i inf) and tanh(+-inf + i NaN) were (NaN, NaN), now (+-1, +0).
- tanh(NaN +- 0i) was (NaN, NaN), now (NaN, +0).
- tanh(+-inf + iy) had imaginary +0, now with sin 2y's sign.
- tan(x +- i inf) had real +0, now 0 signed like sin 2x (C99).
- tan(+-0 + i NaN) was (NaN, NaN), now (+0, NaN).
- The imaginary zero of tanh(x - 0i) and the real zero of tan(-0 + iy) are
  +0, as XLA:CPU writes them (BEFORE agreed; C99's conj symmetry would say
  -0).

Gradients: jax derives d tan = 1 + tan^2 and d tanh = 1 - tanh^2 from the
primal, so they inherit the value's error. In the scale of jax's rules,
|got - ref| / (eps max(1, |f|^2)) (|f|^3 for f''), on the second review's
set (`round3/grad_scaled-fix13.txt`, reference `review2-accuracy/out/ref_grad.npz`):

| max (p99.99) | XLA:CPU | BEFORE | FIX11 | FIX |
|---|---|---|---|---|
| tanh jvp / vjp | 9.26 (6.7) | 10.8 (8.6) | 11.9 (9.47) | 5.71 (4.9) |
| tanh f'' | 31.7 (21.7) | 41.1 (28.2) | 39.4 (32.2) | 16.0 (14.4) |
| tan jvp / vjp | 7.78 (6.45) | 12.5 (8.16) | 12.0 (9.34) | 6.87 (5.44) |
| tan f'' | 28.0 (20.3) | 40.4 (28.2) | 48.0 (31.9) | 16.6 (13.8) |

Componentwise, the real part of 1 -+ f^2 cancels near |f| = 1 on every
backend (1e9-ULP maxima on CPU and BEFORE too); there a 1-ULP change of f's
real part next to 1 moves f' by 2^-23 absolute, which is all the
componentwise "excess" counts in `round3/table-fix13-r1.txt` are. The test
holds the imaginary part within 16 ULP of CPU and the real part within 8
ulps of 1 + |t|^2.

Forms: the lowering lives in the op emitter, so it is the same everywhere
it is reached. The tests cover compiled graphs, eager dispatch, counted
while / scan bodies, a data-dependent while, a lax.cond branch, vmap and a
jax.export round trip. Complex never reaches msl_scan: a complex scan stays
a counted `stablehlo.while` with a compiled body (tape test). Real
f32 / f16 / bf16 tan / tanh are bit-identical BEFORE vs FIX, jit and eager
(`round3/paths/paths_cmp-fix13.txt`; FIX11's: `review2-regression/logs/paths_cmp.txt`).
The same probe shows jit, eager, vmap, nested jit, scan, fori, dynamic
while, cond, export, the jvp primal, a transposed and a broadcast operand
all bit-identical to the kernel's jit output, and different from the
fallback's; `test_every_form_reaches_the_kernel` pins that (the small-|a|
table at KERNEL_BOUND, where the fallback measures 7).

## The same class, fixed here: complex exp inside sinh / cosh

The sweep found complex sinh / cosh returning inf where the value is
finite:
- |Re z| in (88.7, 89.4), e.g. sinh(89.5+1e-38j).im = 4.35;
- wherever cos / sin of Im z is small, e.g. sinh(100+4.712389j).re = 1.6e35.

The mechanism:
- jax serializes with StableHLO's complex-math expander, which turns
  exp / log / log1p / sqrt of complex into real ops. Its exp forms
  (e^(a/2) cos b) e^(a/2) once e^a overflows.
- `chlo.sinh` / `chlo.cosh` are legalized AFTER that, into
  e^(z + log 1/2) +- e^(-z + log 1/2).
- Those complex exps reach the plugin's own complex exp (`kExp`), which
  multiplied an overflowed e^a by cos b.
- XLA:CPU runs the expander again after its CHLO legalization.

Fix: `kExp`'s complex arm takes the expander's overflow path. Review 1's
270k-point ops set confirms it: 342 components per op of sinh.im and
cosh.im improved, from inf or huge to CPU-like, and none got worse. exp,
sin, cos, expm1, log and sqrt are bit-identical to BEFORE. The top-level
complex exp never reaches this arm (tape-checked control test).

**Not fixed:** sinh / cosh still have a large cancellation class, on both
backends. In the legalization's e^(z + log 1/2) - e^(-z + log 1/2), a small
real part cancels: on review 1's set sinh.re has 10069 excess components
and cosh.im 8966 (BEFORE 10070 / 9267). Metal reaches 1.5e7 ULP there and
CPU 6e6, e.g. sinh(3.4e-8-13.58j).re. Excess counts for sinh / cosh depend
on the grid; round 1's grid gave 904 -> 176. This class is pre-existing and
deferred.

## All complex64 elementwise ops (round 1's grid, normal class, ULP vs mpmath)

The full table is `sweep/table.md`: max / p99 per component. "Excess" means
components where Metal > max(4, CPU + 2). The last column counts Metal
inf/NaN where the reference is finite, as BEFORE / FIX (CPU). The counts are
for round 1's grid and change with the point set. Huge maxima shared with
CPU belong to the formulas themselves: overflow strips like
sin(4.71 + 88.8j), huge-argument reduction, and branch cuts on signed-zero
axes that mpmath cannot see.

| op | lowering | CPU re / im max | FIX re / im max | excess BEFORE / FIX | inf/NaN BEFORE / FIX (CPU) |
|---|---|---|---|---|---|
| tan, tanh | stablehlo.tan / tanh -> `mjn_ctanh` / `mjn_ctan` kernel, fallback ctanh_parts (BEFORE: MLX kernel) | 3 / 3 | FIX3: 4 / 4 (FIX on the 9.4M sets: 3, above) | 8420 / 0 (FIX3) | 0 / 0 (0) |
| sinh | CHLO legalization -> plugin complex exp | 8.5e8 / 9.5e6 | 8.5e8 / 9.5e6 | 904 / 176 (grid-dependent, see above) | 772 / 0 (0) |
| cosh | CHLO legalization -> plugin complex exp | 25 / 8.5e8 | 25 / 8.5e8 | 904 / 176 (grid-dependent) | 772 / 0 (0) |
| sin, cos | jax composition -> real ops | 1.1e9 / 2.3e8 | same | 0 / 0 | 1486 / 1486 (1486) |
| exp | complex-math expander -> real ops | 3 / 2 | 5 / 3 | 2 / 2 | 0 |
| expm1 | plugin composition (C99) | -- | -- | 88 / 88 (<= 62) | 532 / 532 (532) |
| log, log10, log2 | expander -> real ops | 1-2 / branch | 2-3 / branch | 0 / 0 | 0 |
| log1p | expander -> real ops | 1 / 1 (p99) | 2 / 1 (p99) | 0 / 0 | 40 / 40 (40) |
| sqrt | expander -> real ops | 2 / 2 | 4.7e5 / 4.7e5 | 48 / 48 | 0 |
| rsqrt | plugin composition conj(csqrt)/cabs | -- | -- | 10 / 10 | 0 |
| asin, acos, atan, asinh, acosh, atanh | CHLO legalization -> real ops | p99 1-2 | p99 1-3 | 0 / 0 | atan/atanh 80 / 80 (80) |
| abs | jax hypot composition | 1 | 1 | 0 / 0 | 0 |
| sign | plugin z/cabs | p99 2 | p99 2 | 0 / 0 | 0 |
| square, multiply, z**3, z*conj(z) | MLX complex multiply | -- | -- | 0, 44, 64, 21352 | 0, 0, 444 (444), 404 (404) |
| divide, reciprocal | MLX complex divide | 2 | inf | 6251, 4880 | 4173, 3360 (0) |
| pow | MLX complex power | -- | inf | 26973 | 4996 (141) |
| logistic | expanded exp + MLX complex divide | -- | inf | 5627 | 4601 (0) |
| sinc | jax composition + MLX complex divide | inf | inf | 1172 | 1522 (1414) |
| exp2 | expanded exp of z log 2 | huge (both) | same | 48 (both bad) | 0 |
| add, subtract | MLX | 0 | 0 | 0 | 0 |

Not fixed here. These are reported, and per Oleg's rule a minor bug that
breaks no upstream test may wait until after 0.12.0:

- **divide / reciprocal / pow, and logistic / sinc through them**: NaN or
  inf at |z| > ~1.8e19 or < ~1e-19. The MLX fork already fixes complex
  divide and power at extreme magnitudes (gap notes section 3.1); not
  duplicated here.
- **z * conj(z)**, and any a*b whose imaginary part cancels: MLX's complex
  multiply contracts a*d + b*c into an fma. The imaginary part of z*conj(z)
  is then minus the rounding error of re*im instead of 0 (21,352 grid
  components; at most ~1 ULP of |z|^2; CPU gives exactly 0). The same
  mechanism is behind multiply's 44 cancellation points and z**3's 42-ULP
  imaginary part at (-6.28 - 11j) (CPU 2). It also flips zero signs:
  x * (1+0j) is not the identity on Metal (XLA simplifies it away).
- **sqrt** within ~10x of the smallest normal (e.g. sqrt(1.18e-38 +
  1.11e-37j): 4.7e5 ULP, 5 % off). The expander's real-op formula has
  subnormal intermediates there, which Metal flushes: the FTZ class.
- **rsqrt** at |z| > FLT_MAX (e.g. (3e38, 3e38)): cabs overflows and the
  result is 0 instead of ~4.5e-20 (10 components). A scaling fix like
  csqrt's would be cheap.
- **expm1** (complex): up to 62 ULP where the real part cancels
  (z = 0.133 + 0.5j); CPU is 20 there. Both are inaccurate; Metal is ~3x
  worse.
- **expm1** (real f32): `expm1_f32` is 3-4 ULP on 0.25 <= |x| < 3 (CPU 1),
  through its exp(x) - 1 arm. `expm1_accurate` could replace it. That
  changes real-model numerics (softplus / elu users), so it is a separate,
  measured change.
- **exp**: 5 ULP at 100 +- 4.712389j (the overflow arm's extra rounding;
  CPU 0).

## Cost

Paired, interleaved (arm order rotated by rep), fresh process per cell, 4
reps (XLA:CPU as an extra arm on rep 1), each cell its own lock hold,
timed through np.asarray (`round3/probes/bench.py` -- the second review's
bench -- `round3/tools/cost.sh`, `round3/cost/paired.jsonl`,
`round3/cost/summary.txt`). Cases:
- **alone**: jit(sum(abs(f(z)))), one dispatch plus a reduction;
- **out**: jit(f), the result copied to the host;
- **loop**: jit of a fori_loop of 32 DEPENDENT steps w -> f(w) * (1.1+0.3j),
  the steady-state, in-graph cost: mx::compile fuses BEFORE's 32 MLX tanh +
  multiply steps into one kernel, while FIX's kernel is a dispatch of its
  own each step, with the multiply in between.

Min ms BEFORE -> FIX, paired geomean of medians FIX / BEFORE (per-rep
spread in summary.txt), FIX / FIX11 (round 2's kernel with the GPU's
cos / sin), and FIX vs XLA:CPU (min / min):

| cell | BEFORE | FIX | FIX / BEFORE | FIX / FIX11 | FIX / CPU |
|---|---|---|---|---|---|
| tanh alone 1e3 | 0.147 | 0.151 | 1.11x (noisy, 0.75-1.45) | 1.12x | 12x (dispatch floor) |
| tanh alone 1e5 | 0.148 | 0.161 | 1.09x | 1.06x | 1.4x |
| tanh alone 1e6 | 0.171 | 0.200 | 1.21x | 1.10x | 0.30x |
| tanh alone 1e7 | 0.433 | 0.813 | **1.88x** | 1.10x | 0.13x |
| tanh out 1e6 | 0.274 | 0.292 | 1.10x | 1.02x | 0.16x |
| **tanh loop 1e4** | 0.202 | 0.325 | **1.38x** | 1.03x | 0.28x |
| **tanh loop 1e5** | 0.232 | 0.419 | **1.61x** | 1.03x | 0.03x |
| **tanh loop 1e6** | 0.625 | 1.560 | **2.26x** | 1.04x | 0.01x |
| **tanh loop 1e7** | 4.684 | 18.879 | **4.00x** | 1.01x | 0.02x |
| tan alone 1e3 | 0.167 | 0.143 | 0.91x | 1.02x | 13x (dispatch floor) |
| tan alone 1e6 | 0.278 | 0.204 | 0.69x | 0.97x | 0.30x |
| tan alone 1e7 | 3.838 | 0.829 | 0.22x | 1.07x | 0.14x |
| tan loop 1e6 | 4.651 | 1.567 | 0.34x | 1.04x | 0.01x |
| sinh alone 1e7 (kExp change) | 5.494 | 6.668 | 1.19x | 1.00x | 0.81x |
| real tanh alone 1e7 (control) | 0.343 | 0.332 | 1.01x | -- | 0.76x |

Plainly:
- **tanh, isolated:** within noise to 1.2x up to 1e6 elements (the dispatch
  floor dominates there -- this is the only sense in which round 2's "within
  noise from 1e3 to 1e6" held), 1.9x at 1e7: the kernel does more arithmetic
  than MLX's tanh (two expm1, the Payne-Hanek sin / cos, double-float
  products, two precise divides plus corrections).
- **tanh in a compiled loop body (steady state): 1.4x at 1e4, 1.6x at 1e5,
  2.3x at 1e6, 4.0x at 1e7.** The second review measured 2.10x at 1e6 on
  FIX11. The cause is fusion, not arithmetic: FIX / FIX11 is 1.01-1.04 in
  every loop row, while BEFORE fused all 32 steps into one kernel.
  Smaller shapes cost less: the third review measured 1.28-1.34x for a
  64-step recurrent scan (h = tanh(0.5h + x)) at 250 to 1e5 elements per
  step, 1.13x / 1.32x for a fused chain at 1e6 / 1e7, and 1.03-1.04x for an
  isolated tanh whose output is copied to the host
  (review3-regression/out/cost_summary.txt).
- **tan:** BEFORE was already a composition (mx::tan plus the pole
  re-assembly), so the kernel makes it 3-5x FASTER at 1e6-1e7, in a loop too.
- **The round-3 sin / cos** (FIX vs FIX11): 1.0-1.1x everywhere.
- **sinh / cosh** pay 1.19x at 1e7 for the overflow-safe complex exp, a
  separate change (decision listed separately).
- **vs XLA:CPU:** FIX is faster than CPU from ~1e6 elements isolated and from
  1e4 in loops; slower below ~1e5 isolated (the dispatch floor, as before).
- Removing the loop cost needs fusion: the same body as MLX's complex
  `Tanh` / `Tan` functor (fork patch (b)), so that mx::compile fuses it with
  its neighbours like MLX's own tanh. The plugin cannot do that without the
  fork; the fused-op spelling cannot carry the Payne-Hanek reduction (a
  table lookup) and split into several kernels even without it (17x, arm
  FIX8).

## Validation (FIX)

All on FIX (`frozen-j012-ctan-fix13-72ffe436.dylib`). Logs are in
`round3/`, `gates/*-FIX13.log`, `upstream-FIX13/`.

- `pytest tests/`: 4300 passed / 109 xfailed / 1 failed
  (`round3/pytest/full-FIX13.log`); the failure is the known flake
  `test_output_alias.py::test_the_holder_table_is_linear_in_the_pieces`
  (37 vs < 25), which passed on two reruns of the file on FIX and on
  BEFORE (`round3/pytest/alias-*.log`). 4301 = main's 4271 plus the 30
  tests in `tests/test_complex_tan.py`.
- `tests/test_complex_tan.py` per arm (`round3/pytest/newtests-*.log`):
  BEFORE fails 28 of 30 (the 2 controls pass); round 1's FIX3 fails 10; round 2's
  FIX11 fails 8 (the band / pi2 / small tables for tan and tanh,
  `test_every_form_reaches_the_kernel`, and the kernel arm of
  `test_kernel_and_fused_fallback`, all on the GPU's cos / sin); FIX passes
  all 30.
- `execute_test.py`: all cases match CPU. `buffer_layout_test`: PASS, 295
  checks. `texmo_gate.py`: 106/106 (22 via sensitivity scaling).
  `ingest_test.py`: 0 failed on the second run; the first run failed 2
  memory-governor timing cases (`sys ceiling ... 186 MB past it`, `no
  double count ... 1 of 16 trials acted`: page-cache / system-memory state,
  no complex op involved; `gates/ingest_test-FIX13-try1.log`).
- Pinned upstream suite, 22 files on FIX (`round3/upstream-FIX13-vs-BEFORE.txt`):
  every file that exercises complex tan / tanh (`lax_test`,
  `random_lax_test`, `lax_numpy_operators_test`, `lax_numpy_test`,
  `lax_autodiff_test`, `jet_test`, `unary_ops_accuracy_test` -- 0 tests on
  every arm) and the wider set round 1 had run only on FIX3 (`api`,
  `custom_api`, `array_api`, `batching`, `lax_control_flow`, `debug_nans`,
  `sparsify`, `shard_map`, `scipy_stats`, `shape_poly`, `nn`, `ann`,
  `experimental_rnn`, `export_harnesses_multi_platform`). Failure ids are
  identical to BEFORE (suite-m12) in every file; counts too, except the
  one outcome change: `lax_test.py::FunctionAccuracyTest::testFailureOnComplexPlane_tanh_complex64`,
  SKIPPED -> PASSED, as on CPU.
- Why that test flips: BEFORE skipped it with "detected success in regions
  ninf.imag, pinf.imag, ninfj.imag, pinfj.imag". At those infinite edges
  BEFORE matched jax's mpmath reference. FIX now agrees with CPU and C99
  there instead (the special-value changes above), which turns the skip
  into a pass.
- Of the 9 complex-plane ids that CPU also fails,
  `testSuccessOnComplexPlane_tan_complex64` is the tan one. It still fails,
  now with exactly CPU's failure: its mpmath reference wants NaN at
  tan(-inf +- i inf), and FIX and CPU answer C99's +-i.
