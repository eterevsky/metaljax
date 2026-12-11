# msl_scan dtype semantics (2026-11, the jax 0.12 campaign)

msl_scan compiles a counted loop's elementwise body into ONE generated Metal
kernel (`plugin-native/metal/metal_msl.cc`, `metal_msl_emit.cc`; scalar /
vector / coop modes, CLAUDE.md items 7-9, 12, 18).  It spelled every op from
two dtype-blind tables, so an op that means something else on an integer, or
whose Metal builtin has other edge semantics than XLA's, came out of the
kernel silently wrong -- and right under `METALJAX_MSL=0`.  Found by the
misview item's fixer: a u32 xor-carry `lax.scan` answered `[1, 1, 1, 1]`
(XLA:CPU `[1630638639, ...]`).  Oleg's rule (2026-11-02): our bug, not in
stock jax -> fix it, even at a cost, with tests.

Reference: XLA:CPU through jax, bit for bit.  Two accepted differences,
where the kernel must equal the plugin's own interpreted (compiled-graph)
path bit for bit instead -- not go beyond it:

1. NaN sign/payload of a NaN produced by arithmetic, a conversion or a float
   select (the GPU canonicalizes; docs/coverage.md known difference, 2026-11-03).
2. Which zero max/min/clamp return on a -0/+0 tie (MLX's Maximum answers its
   second operand; a fork fix is pending Oleg).

Plus the long-standing known one: Metal flushes f32 subnormals in arithmetic,
compares and conversions on both paths (CLAUDE.md "denormal FTZ"); the tests
accept a kernel flush only where METALJAX_MSL=0 flushes the same (decided,
review round 3).

Integer division by zero was a third exception until review round 3.  Per
Oleg's rule it now matches XLA:CPU on BOTH paths (below): x / 0 == -1
(all-ones unsigned), x % 0 == x, INT_MIN / -1 == INT_MIN, INT_MIN % -1 == 0,
with jnp's `//` and `%` following -- and no divisor is UB any more on either
path.

Two places where the kernel DOES go beyond the interpreted path inside class
1, both pre-existing and declared case by case in the tests (`beyond`): a
bf16 select of a NaN CONSTANT (the kernel moves its bits as XLA:CPU does;
the interpreted bf16 select, MLX's where through float, canonicalizes), and
IEEE identities against a constant (`x + -0`, `x - 0`, `x * 1`, `x / 1`:
the shader compiler folds them to x, keeping an input NaN's payload as
XLA:CPU does, where the interpreted path computes them and canonicalizes).
Decided (Oleg, review round 3): both stay as declared, inside the NaN
exception.

## Audit

Probe `logs/jax0120/mslbits/probes/msl_audit.py` (1468 cases: every op x
dtype class in five harnesses -- `map`/`fold` scalar, `vec` F=3 vector,
`coop` F=8, `red` register-reduce vector -- over special values, plus AD,
hoisting, x64, accumulators, realistic producers; mode read off the
METALJAX_DEBUG narration), and review round 1's probes
(`logs/jax0120/mslbits/review1-*/`, rerun in `logs/jax0120/mslbits/r1/`:
signed overflow, counters, x64 constants, division at INT_MIN, -0 pads, bf16
fission and multiply-reduce, 196k-sample transcendental sweeps), and review
round 2's (`logs/jax0120/mslbits/review2-*/`: XLA:CPU's bf16/f16 reduce
structure, f32 -> i64, x / 0 in plain jit; CPU-only model checks rerun and
extended in `r2/out/cpu_tree_model.txt`).  Machine tables:
`out/audit-table-final.md` (round 0), `r1/out/audit-sum-R1e.txt` (round 1).

| op / spelling (BEFORE) | dtypes | BEFORE kernel | fix |
|---|---|---|---|
| not `!x`, and `&&`, or `\|\|`, xor `!=` | all ints, all modes | WRONG (logical: 0/1) | `~ & \| ^` for ints; logical kept for pred |
| add / sub / mul / negate: C's signed `int`/`long` operators | i32, i64 | WRONG where the result overflows and is compared: the compiler folds through the UB -- `(-x) > 0` true at INT_MIN, `x*x >= 0` always true, `c + 1 > c` always true (a saturating counter wrapped to INT_MIN) | through the unsigned twin: `as_type<int>((uint)a + (uint)b)` -- same instructions, defined wrap |
| u16 multiply (promotes to int: 65535 * 65535 overflows it) | u16 | no failure demonstrated (`ovf-sq-gt-u16-map` is a control) | DEFENSIVE (UB hygiene): through uint |
| loop counter `a*((int)t+start)+b`, and its compile-time fold | i32, i64 | WRONG past int32: `(i + 2147483644) > 0`, `(i * 1000000007) > 0`; the fold kept int64 coefficients, 64-bit counters wrapped at 32 bits | fold in uint64 truncated to the counter's width; the int spelling kept only when no intermediate leaves int32 over the trip (every texmo kernel), else through uint/ulong |
| integer register reduce `_s += x` | i32, i64 | UB on overflow (same class); no failure demonstrated on its own (`ovf-redreg-sq-ge0-i32-vec` also holds the wrapped multiply) | DEFENSIVE: the wrapping add |
| float register reduce `_s += x` (vector mode, `kRedReg`) | bf16, f16 | WRONG past 32 registers: one sequential fold where XLA:CPU tree-reduces (below) -- round 1's binary on the seed-12 test cases: bf16 W=33 8/24 outputs off (16/24 with a multiply), W=64 22/24 (16/24), f16 W=33 11/24, W=64 21/24, a few ULP each (METALJAX_MSL=0 the same) | XLA:CPU's 32-wide tree (`TreeRegSum`); W <= 32 and f32 unchanged |
| convert float -> i64 / u64 `(long)x` | f32 f16 bf16 -> i64 u64 (x64) | WRONG out of range: f32 1e20 -> i64 read 7766281635539976192 (wraps mod 2^64; XLA:CPU INT64_MAX), bf16 1e20 -> u64 16717361816799281152 (METALJAX_MSL=0 the same) | saturating `mj_f2l` / `mj_f2ul` (NaN -> 0); fixed on the interpreted convert too |
| INT64_MIN literal `-9223372036854775808` | i64 | WRONG: Metal read it as 0 (`x + INT64_MIN` returned x) | `(-9223372036854775807L - 1L)` |
| max/min `metal::max/min` | f32 f16 bf16 | WRONG: drops NaN (relu(NaN)=0) | MLX's Maximum/Minimum exactly: `(a > b \|\| isnan(a)) ? a : b`; one compare + select against a non-NaN constant (relu, clip) |
| clamp `min(max)` | floats | WRONG: clip(NaN) = bound | same, interpreted handler's order |
| clamp/clip, max/min with a literal | i8..u32, f16 | never BUILT (ambiguous overload): every launch failed, retired, program rerun | operands cast to the op's type |
| sign `metal::sign` | floats | WRONG: sign(NaN)=0, sign(-0)=+0 | `mj_sign` (NaN, +-0 to themselves, f32/bf16 subnormal to its signed zero as CPU); the interpreted sign(-0) too (round 3) |
| sign | ints | never BUILT (`metal::sign` is float-only) | `(x > 0) - (x < 0)` |
| log1p `log(1 + x)` | floats | WRONG: 0 below 2^-24, log1p(1e-7) = 1.19e-7, -0 -> +0 | MLX's `log1p` (Goldberg), precise log, in float -- bit-equal to the interpreted path |
| expm1 `mj_expm1` (Kahan everywhere) | floats | WRONG: NaN for x = inf / past 88.7, -0 for x -> -inf; 2-6 ULP off the interpreted path on \|x\| >= 0.25 | the interpreted split: `exp(x) - 1` for \|x\| >= 0.25 (bit-equal to METALJAX_MSL=0 there, elu/celu/selu now exact vs CPU), Kahan inside (1-3 ULP from MLX's Juffa expm1f, within the ULP budget) |
| concatenate = float ADD of padded parts | floats | WRONG: -0 -> +0, subnormals flushed, NaN payload lost | `mj.concat`: bitwise OR of the disjoint parts |
| pad with value -0.0 (`IsZeroConst` admits it, kernel fills `(T)0`) | floats | WRONG: every padded slot +0 | declined (`pad with -0.0`); +0 pads unchanged |
| NaN constant -> `NAN` | floats | WRONG for a non-canonical NaN moved by select (bf16 NaN splat = test_layouts' strict xfail) | exact bits via a volatile (`mj_*_bits`), so arithmetic still canonicalizes as the interpreted path does |
| in-lane dot (two loop values) | bf16 | WRONG: products and sum rounded in bf16 (1-2 ULP) | f32 products and sum, one rounding (XLA's dot) |
| multiply + reduce recognized as a dot (`ReduceAsDot`) | bf16 | WRONG: f32 products and sum where the program rounds each product and partial sum (358/512 1-2 ULP) | f32 only; a bf16 product-sum stays multiply + register reduce where the mode holds it, else declines |
| hidden accumulator stacks (loop fission: weight/bias gradients) | bf16 | WRONG: summed in f32 over ALL steps, one rounding, where the program rounds the bf16 carry every step (hand-written dW 64/64 wrong, up to 9 %; jax.grad of a bf16 tanh-RNN dW 48 ULP, db 21 ULP) | exact per-step chain (`MatchAccumExact`): each dot rounded once, a bias reduce folded as XLA:CPU folds a bf16 reduce (`MslPlan::xla_cpu_reduce`, below), groups added in the program's left-deep order, then a sequential fold onto the carry -- one generated kernel per accumulator (`MslPlan::exact_accumulate`) |
| ...its bias reduce (round 1: one sequential fold over the reduced extent) | bf16 | WRONG past 32 batch rows (review round 2), round 1's binary on the seed-0 coop cases: raw reduce B=33 3/8 elements off (1 ULP), B=256 6/8 (up to 5), B=1100 8/8 (up to 9); jax.grad of a bf16 RNN B=256 8/8 -- worse than BEFORE's f32 sum at B=256 | XLA:CPU's TreeReductionRewriter structure: 32-wide kSame windows, recursively, per-dim windows over several reduced dims; bit-exact at B = 33, 64, 256, 1100, over (B, 3), over (40, 40) (both dims windowed) and over dims (0, 2) of (40, 3, 8) (a kept dim between) |
| hidden accumulator stacks | f32 | ULP-level: one reassociated sum (unchanged since 0.2.0) | unchanged (see open items) |
| divide `a / b` | ints | WRONG at x / 0: -sign(x) at 32 bits and narrower (XLA:CPU -1), 0 for an unsigned 0 / 0 (XLA:CPU all-ones), and a divisor the shader compiler can prove zero (`x / (x - x)`, `x / (x & 0)`) was UB it folded to 0 (METALJAX_MSL=0: x, and -sign(x) for `x & 0`) | `mj_div` (round 3): XLA:CPU's safe divisor + select -- x / 0 == -1 (all-ones unsigned), INT_MIN / -1 == INT_MIN, no UB; the interpreted handler the same (`int_safe_div`, below); the constant-zero decline of rounds 0-2 is gone (a literal zero divisor is a kernel again) |
| remainder | ints | declined | still declined (no kernel spelling); right on the interpreted path (below) |
| a use of a scalar-mode STATE carry through a view (slice, transpose, broadcast; emitted as the lane's own register, its shape/strides/offset ignored) | all, scalar mode | WRONG (review round 3, pre-existing): `a + a[0]` read 2a, `h + h[:, :1]` 2h, `h.T` h, a stacked `h[:, :1] + x`, a u32 FNV hash folding `h[:, :1]`, a bf16 state, a rank-0 state fed `h[2, 3]` -- 15/16 to 223/256 elements off; vector/coop declined these all along (`CheckStateView`) | `CheckScalarStateView`: a use must address the element the lane loaded (the state's own layout up to unit dims, offset 0, no broadcast over a dim the state has), else declines; a state of fewer dims broadcast over the lane space, and a unit reshape, keep the kernel |
| coop dot CSE (`dot_memo_`), keyed by data, weight source, roles, weight offset and shape -- not the weight's strides | coop, all float dtypes | WRONG (audit, pre-existing): one square weight at two views, `h @ W` and `h @ W.T`, shared the first dot's value -- every element of the state off (f32, bf16; F = 8, 16); vector mode right | key carries the weight's strides and the dot's dtype |
| a register reduce (`kRedReg`) transposed or broadcast across lane dims (its value computed from the operand's lane layout, its own shape trusted) | vector mode, rank-2 lane spaces | WRONG (audit, pre-existing): on a square (4, 4) lane space `sum(x, -1).T` read `sum(x, -1)`, `s[:, None, None]` of a reduce of a (4, 3) read sat on the read's own lane coordinate -- 36/48 elements off | `Sym::rmap` (which operand dim each result dim is) moved by every view; `CheckRedRegView` declines a dim on another lane coordinate; broadcasts that keep the dims in place stay kernels |
| `dynamic_update_slice` into a VIEW of the carry (raw StableHLO; jax's own lowerings clamp the index and decline earlier) | all | CRASH: a transposed target segfaulted the process (the view of the updated carry has no update record, null dereference); a reshaped or broadcast target was written at the carry's own layout | declined (`dynamic_update_slice target: a view ...`, and `a view of an updated carry returned as the carry`) |
| a dot's RESULT under a view: transposed (`(h @ W).T`, `swapaxes(h @ W, 0, 1)`: `TransposeSym` permutes its roles) or broadcast between lane dims (`broadcast_in_dim(h @ W, (B, B, F), (0, 2))`: `Broadcasted` inserts a kOne dim) -- either way still computed from the data's lane layout | coop (both forms), vector (the broadcast; it checked reg-last / ascending only) | WRONG (review round 4, pre-existing): square coop state 62-64/64 (F = 8), 254-255/256 (F = 16), the jax.grad of such a body (dW, dh0, dX every element), `swapaxes` 96/128; the broadcast 46/96 coop, 100/144 vector, 1280/1536 at B = 8 | `CheckDotView` (both emitters; coop before its CSE, whose key has no roles): every non-unit dim must sit where the data's layout computes it -- the output feature on the register axis, a data-following dim on its data dim's coordinate, an inserted dim on a coordinate the data does not vary along -- else declines; leading broadcasts and unit reshapes keep the kernel |
| coop interior unit dims: `CoopOff` kept unit dims in place, and Bshape of a (B, 1) lane contribution (a stacked `hn[:, None, :]` the unit squeeze cannot drop, a dot inside) made a spurious (B, B) space | coop | WRONG (review round 4, pre-existing): the state and every dot on lane 1, the stacked write on lane 0 -- 22-126 of 48-144 elements, run to run different (several threadgroups write one element) | `CoopOff` / `CoopLanePos` drop unit dims and right-align, as vector mode does; the coop lane space drops each contribution's non-leading unit dims (leading ones kept: a batch-1 cell keeps its (1, F) space and its source) -- the cells keep coop kernels, no longer B-fold redundant, and a (B, 1, F) state is a coop kernel now |
| vector-mode iota axis under interior unit dims (aligned without dropping them) | vector | WRONG (review round 4): `(hn + arange(B)[:, None])[:, None, :]` 27/36 on the (B, B) space a (B, 1, F) stacked value makes (vector keeps such spaces; every other value ignores the spurious coordinate) | the axis' lane coordinate from `VecLanePos` |
| a batched dot's weight lane index (`idx + lane rank - data lane rank`) under an interior unit dim in the data | vector | WRONG (round 4 audit): a (4, 1, 3) state's batched einsum 8/12 | `VecLanePos` of the data |
| weight-layout normalization of a source also READ per step (`MslPlan::run` replaces the source's buffer with the transposed copy for every use) | coop, vector | WRONG (review round 4, the 0.4.3 "reads & weights sid overlap" leftover): `h @ M.T + dynamic_slice(M, (i, 0))` in a while_loop 16/16 coop, 8/12 vector (12/12 in the test's seed), bf16 too | such a source keeps its own layout (as the bf16 conversion already did) |
| a static-index update stack (kStack: the DUS chain an unrolled inner loop leaves) under `broadcast_in_dim` -- its parts kept their shape | vector | WRONG (round 4 audit): a dim inserted in front of the stack axis written at index 0 only (101/144), one after it shifted the strides (134/144); a unit dim inserted inside it a BUS ERROR in the planner (the unit squeeze erased past the end of a part's shape) -- every binary | the parts are broadcast with the stack (a leading-unit insertion keeps the old form, which was right); stack writes address a part dim for dim; `DropDim` declines an out-of-range or non-unit axis; a transpose of a reshaped accumulator declines (its perm would be read out of range -- not demonstrated, UB hygiene) |
| a counter-indexed row (`dynamic_slice` / `dynamic_update_slice` whose index is affine in the counter: a while_loop with `allow_negative_indices=False`, a public jax kwarg, or raw StableHLO) addressed as `a*i + b` with no clamp, and a write's rows never checked to be ALL the carry's | all, all modes | WRONG (review round 5, pre-existing since the native port): XLA clamps the start; reads past the end, negative, reversed, stride 2, start != 0 out of range: 6/6 (scalar), every element in vector / coop; writes 11-23/42, out-of-range ones possibly outside the buffer (a GPU-fault risk); a write that skips rows, every index in range, returned them as the fresh buffer's 0.0 where the carry's init (-7.0) belongs (12/42) | `CounterRows`: every row over the whole trip in [0, dim) and the int32 index arithmetic in range, else declines (`dynamic_slice index ...` / `dynamic_update_slice index ...`); a write must cover every row of its carry (|a| = 1 and trip = dim, or one row of a one-row carry), else declines (`dynamic_update_slice rows ...`).  Scans (rows `i` or `T-1-i` over all T) are unchanged |
| a STATIC start past the end (`dynamic_slice` at a constant, or an update stack written / read at one) used as is | all | WRONG (review round 5): a constant read past the end 6/6 scalar, every element vector / coop; a stack read at a clamped row read the stack's base (zeros) instead of the part written there | clamped at plan time as XLA clamps it (`ClampStart`), the kernel kept; an update stack written past the end becomes complete and is a kernel now (it declined, "partial stack write") |
| a `dynamic_slice` of a VIEW of its buffer (transposed, row-sliced, broadcast): the read leaf addressed `i * numel(row)` of the buffer itself and dropped the view's strides and offset | all | WRONG (round 5 audit, pre-existing): `dynamic_slice(M.T, (i, 0))` read M's row, `M[1:]` read row i, a broadcast row read the whole matrix -- every element, all modes | declined (`dynamic_slice of a view ...`) unless the view is a contiguous prefix of the buffer's flat layout: offset 0, row-major strides on every dim of size > 1 (`M[:k]`, a unit-dim reshape, `expand_dims` keep the kernel -- round 5 declined them too, ~8.4x; round 6 restored them, 1.00-1.02x of main) |
| integer accumulator carries routed through the exact per-step chain (round 1 made every non-f32 accumulator take it; only bf16 / f16 run there) | ints | RETIRED AT LAUNCH (review round 5, round 1 regression): "exact accumulation of an unsupported dtype", the loop rerun interpreted -- right, 10-24x slower (`cnt + xs.sum(0)` over int32) | integers keep the one post-kernel sum (wrapping addition is associative: exact in any order), as on main |
| an integer cross-lane DOT accumulator (the post-kernel `mx::matmul`, float-only) | ints | RETIRED AT LAUNCH on every binary since the native port (round 5 audit) -- right, slow | declined at plan time (`integer cross-lane dot accumulator ...`): same speed, no failed launch |
| a static `dynamic_slice` window over an update stack (kStack) that is not one whole written row -- two rows, a column or batch window, a clamped multi-row start -- sliced from the stack's base | all modes | WRONG (review round 6, pre-existing; plain jax: jax's own nested `lax.scan`, read back by `lax.dynamic_slice_in_dim(ys, 0, 2)`): the init (zeros / -7) where the program wrote, 26 kernels in every mode; 2 programs failed outright (UNIMPLEMENTED) | declined (`window over written stack rows [a, b)`) unless the window is one whole written row (the part) or covers no written row (the base) |
| an accumulator operand read straight from a buffer (spec kind 1: the post-kernel slice of the source's INPUT) whose source is a carry the body mutates | all modes | WRONG (review round 6, pre-existing; reach as round 5's counter-indexed rows): summed at the carry's init rows where the program reads its value at step t -- 18 of 18 forms (`acc + dsl(S, i).sum(0)` with S a state, f32 and int32; a cross-lane dot of a state; a stacked output written or read reversed) | declined (`accumulator read of a mutated carry N`); pass-through carries (every scan's xs) keep the kernel |
| an UNSIGNED constant `dynamic_slice` start (u32 >= 2**31, u16 / u8 with the top bit set, u64 >= 2**63) read as its unsigned value | all modes | WRONG (review round 6): XLA:CPU reads a constant DS start as the signed value of its width (row 0); round 5 clamped the unsigned value (the LAST row, all elements wrong), main read out of bounds | `DsStaticIndex`: the signed reading for a constant DS start; DUS and runtime starts keep the unsigned clamp, as XLA:CPU does |
| power, transcendentals | ints | not StableHLO | refused (`MslAdmits`) |
| shifts, popcnt, clz, bitcast_convert | ints | declined (`op stablehlo.shift_left` ...) | unchanged; jax.random in a scan therefore never takes a kernel |
| compare (unsigned, NaN), select, convert to 8/16/32 bits (saturating, NaN->0, RNE), iota, abs(INT_MIN), narrow-int arithmetic (promotes to int) | all | right | unchanged (controls) |
| pow (negative base, integral exponent), remainder f16/bf16, logistic f16/bf16 `1.0f` literals | floats | right up to ULP (precise::pow handles x<0; 1.0f promotes to float) | unchanged |

### Views whose metadata an emitter ignored, and counter-indexed rows (review rounds 3-5)

Every emitter computes a value at the lane its own layout puts it on, so a
view the analyzer RECORDS on a node instead of materializing -- strides and
an offset on a leaf, permuted roles or inserted dims on a dot, a dim map on a
register reduce, an axis on an iota, parts on an update stack -- is correct
only where each emitter honours it.  Round 3's section claimed an audit of
"every leaf kind and view-carrying node in all three emitters"; it covered
leaves, dot WEIGHTS, register reduces and DUS targets, and missed dot
RESULTS, coop interior unit dims, the vector iota, weight/read source
overlap and update stacks (review round 4 found the first four; round 4's
audit, below, the rest).  This is what is covered now.

**The lane rule.**  Each mode places a value's dims on lane coordinates by
one rule, used by every offset, check and emitter of that mode:

* scalar -- dims right-aligned with unit dims IN PLACE (`MslOffStrided`,
  `MslLaneOffset`; the lane space is the Bshape of the same shapes);
* vector and (since round 4) coop -- unit dims DROPPED, the rest
  right-aligned (`VecOff` / `VecLanePos`, `CoopOff` / `CoopLanePos`); the
  last dim is the register axis (coop: the feature thread).  The coop lane
  space drops every contribution's non-leading unit dims.  The vector lane
  space still Bshapes the raw contributions, so a (B, 1, F) stacked value
  beside a (B, F) state gives a (B, B) space; every value ignores the
  spurious coordinate (correct, B-fold redundant lanes -- an open
  performance item, below).

**Node x view op x emitter** (TransposeSym / Broadcasted / Sliced / Reshaped
(unit dims only) / DropDim (unit dims only); "probe" names the sections run
CPU vs kernel vs METALJAX_MSL=0, all exact on the final binary):

* state carry (kLeaf) -- every view op gives a leaf with strides/offset.
  Scalar `CheckScalarStateView` (round 3), vector/coop `CheckStateView`:
  a use must address the element the lane loaded, else decline.  Probes
  r3 `stview`, r4 `dotv` dataT, `unitl` ys-state-mid, `laneamb`.
* pass-through carry, capture, hoisted value, stacked input (kLeaf) --
  loaded per window through their own strides by each mode's offset
  function.  Probes r3 `pview`/`ysread`/`hoist*`, r4 `dotv` xsT-data,
  `unitl` xs-mid-read.
* constant, counter -- shape-free.
* elementwise (kElem) -- every view op is pushed to the operands (a
  transpose of an operand that is not a leaf, constant or iota defers as
  kPerm).
* dot (kDot) -- transpose permutes the roles; broadcast inserts kOne roles
  (sizes kept); slice only along the output feature (a weight window);
  reshape moves unit roles; DropDim declines.  Vector: reg-last and
  ascending data dims (pre-existing) plus `CheckDotView` (round 4) and the
  batched weight's lane index from `VecLanePos` (round 4).  Coop:
  `CheckDotView` (round 4), before the CSE.  Scalar mode has no dot.
  Probes r4 `dotv` (T-state / T-ys / T-both / T-then-elem / T-of-sliced,
  swap01, bid-mid / bid-lead / bid-trail, rs-mid / rs-lead / rs-trail,
  batched / batched-T / batched-unitdata, ad-T; vec, coop F = 8 B = 2 and
  B = 8, coop16), review round 4's `dotbc` / `dotbc2`, `padv`.
* deferred transpose (kPerm) -- composes under transposes, declines
  otherwise; emitted only as the top of a vector stacked write (the write
  strides absorb it); every other emitter use declines.
* pad / gate concat (kPad) -- register-only in vector and coop; a
  broadcast keeping the last dim last broadcasts its operand; slice,
  reshape, transpose decline.  Probe r4 `padv` (unit-mid, bid-mid,
  bid-lead).
* update stack (kStack) -- broadcast: a leading-unit insertion keeps the
  parts, any other broadcasts them to the stack's rank with a unit axis
  (round 4); a static slice at a part is that part; DropDim reaches the
  parts (round 4: guarded); transpose defers (declines); reshape declines.
  Vector stacked writes address a part dim for dim (round 4); coop and
  scalar decline it.  Probe r4 `stackb`.
* iota -- broadcast remaps the axis, slice shifts the start, DropDim
  adjusts the axis (dropping it declines), transpose defers (declines),
  reshape declines.  Vector: the axis' coordinate by `VecLanePos` (round
  4); scalar and coop decline an iota.  Probes r4 `iotal`, review round 4's
  `iota` / `iota2`.
* register reduce (kRedReg) -- `rmap` under every view op but slice
  (declines); vector `CheckRedRegView` (round 3); the other modes have none.
  Probes r3 `redreg`, `rrview` cases, r4 `iotal` redreg-unit-ys.
* accumulators (kAccRed / kAccDot, post-kernel) -- transpose composes the
  output perm; broadcast only as a unit reshape; reshape keeps the perm
  (and a transpose of a reshaped one now declines, round 4); slice and
  DropDim decline.  Probes r3 `accview`, r4 `accv` (db over (F,), (F, 1),
  (1, F) and their transposes, kernel == METALJAX_MSL=0 == CPU; dW forms
  decline).
* weight sources -- normalized only when no per-step read of the same
  source exists (round 4); an elementwise whole of one declines
  (pre-existing); the bf16 copy skips both (pre-existing).  Probes r4
  `wnorm` (MT+row, MT+M+row, M+row, MT-only, row-only, MT+whole, bf16),
  review round 4's `wnorm2`.
* `dynamic_update_slice` targets -- the carry itself only (round 3); the
  rows written in range and covering the whole carry (round 5, below).
* `dynamic_slice` sources (the per-step read leaf) -- the buffer itself or
  a contiguous PREFIX of its flat layout: offset 0, row-major strides on
  every dim of size > 1 (round 5 declined every view that was not the whole
  buffer -- `M[:k]`, `M.reshape(n, 1, F)`, `expand_dims` too, at ~8.4x;
  round 6 keeps those: 1.00-1.02x of main); a transposed, row-sliced
  (offset) or broadcast source still declines (round 5: it was read at the
  buffer's own rows).  The rows read in range over the whole trip.  Probes
  r5 `bview`, `bounds`-family below, review round 6's `prefix6`.
* static `dynamic_slice` windows of an update stack (kStack: the DUS chain
  an unrolled inner loop leaves, jax's own nested `lax.scan` included) --
  one whole written row (the part) or rows no part covers (the base) only.
  Any other window -- two rows, a column or batch window, a clamped
  multi-row start -- was sliced from the base, the init, where the program
  wrote: `lax.dynamic_slice_in_dim(ys, 0, 2)` of an inner scan's ys came
  back as zeros, 26 kernels wrong in every mode on main and round 5 alike,
  reachable through plain jax (review round 6).  It declines now ("window
  over written stack rows"); assembling the window from its parts is the
  perf option.  Two of those programs had failed outright on main
  (UNIMPLEMENTED "msl: hoisted op stablehlo.while": an admitted plan the
  lowering could not express fails the whole jit -- the robustness gap is
  open, below).
* accumulator operands (kAccRed / kAccDot) read straight from a buffer
  (spec kind 1, the post-kernel slice of the source's INPUT) -- only of a
  pass-through carry or a capture.  A carry the body mutates (a state, a
  stacked output being written, another state) was summed at its init rows
  where the program reads its value at step t: 18 of 18 forms wrong in
  every mode on main and round 5 alike (review round 6; reach: the
  `allow_negative_indices=False` / raw-StableHLO spellings of round 5).  It
  declines now ("accumulator read of a mutated carry"); scans' xs are
  pass-through, so no scan changes.
* unsigned static `dynamic_slice` starts -- the signed value of the
  constant's own width, as XLA:CPU reads them (u32 0xFFFFFFFF and 2**31 + 5,
  u16 40000, u8 200: row 0; measured on XLA:CPU, which METALJAX_MSL=0
  matches); `dynamic_update_slice` keeps the unsigned clamp (the last row,
  as on XLA:CPU).  Round 5 clamped the unsigned value for both, so the
  kernel read the LAST row (all elements wrong); main read out of bounds
  (`MslAnalyzer::DsStaticIndex`, review round 6).

**Counter-indexed rows (round 5).**  Every access the kernels address by
the loop counter -- a `dynamic_slice` read, a `dynamic_update_slice`
write, an accumulator's kind-1 slice of a stacked input (the post-kernel
`mx::slice` of rows `a*start+b ...`) -- comes from one of the two analyzer
functions, `DynamicSlice` / `DynamicUpdate`, which now check the rows
against the plan's trip and start (`MslAnalyzer::CounterRows`; the plan is
built and cached per (body, trip, start)).  Static starts (constants, a
counter with a = 0, an unrolled inner loop's index) are clamped there as
XLA clamps them (`ClampStart`) before they become a view, a stack part or
a stack read.  Probes: review round 5's `bounds`, `bounds2`, `bounds3`,
`bounds4` (`review5-semantics/probes/p5.py`, rerun in `r5/out/b/`) and
round 5's `r5/probes/audit5.py` (`bview`, `sclamp`, `cover`, `stackc`,
`intacc`), summarized by `r5/tools/summ.py`: main and round 4's binary
are wrong on 123 of bounds3's 246 cases, 2 of bounds4's 22, 12 of bview's
24, 12 of sclamp's 27, 12 of cover's 30 and 2 of stackc's 10, the final
binary on none (`bounds` and `bounds2`, jax's default spellings, decline
on every binary).  The same run has round 4's binary retiring 78 of
intacc's 84 kernels at launch (main 24: its integer dot accumulators) and
the final binary none.

Probes and outputs: `logs/jax0120/mslbits/r4/probes/audit4.py` (sections
dotv, unitl, iotal, wnorm, stackb, accv, laneamb, padv; 275 cases),
review round 4's `review4-semantics/probes/r4.py` rerun; `r4/out/a/` and
`r4/out/rv/`, compared by `r4/tools/cmpab.py`.  Round 3's binary (r3d) is
wrong on 85 of the audit's cases (stackb's crash included) and the final
binary on none; every review-round-4 case is exact.

Arithmetic on BOTH Metal paths still differs from XLA:CPU where XLA:CPU
contracts `a * b + c` into an FMA (`relu(c * 0.9 + x)`: up to ~80 ULP after
16 steps; and an f16 multiply + reduce, whose products XLA:CPU keeps
unrounded inside the f16 accumulation -- a CPU model check matched 512/512,
8/24 register-reduce outputs 1 ULP off even at W=8, both Metal paths the
same), flushes subnormals, or rounds transcendentals differently (sin,
log1p inside its window, pow in vec/coop where the two Metal paths also
differ by an ULP); none of that is dtype semantics.

## XLA:CPU's reduce: a 32-wide tree, not one fold

`cpu_compiler.cc` runs `TreeReductionRewriter` (window 32).  A reduce whose
reduced extents are all <= 32 is left alone and the CPU emitter folds it
sequentially in row-major index order, from the init, each add rounding to
the dtype (bf16 adds through f32, then round).  Any other becomes a
`reduce_window` (window = stride = min(d, 32) on each reduced dim, kSame
padding: the `ceil(d/w)*w - d` pad split low = half, high = the rest; each
window folded row-major from the init; padded positions skipped) and a reduce
of the window results, rewritten again while an extent exceeds 32.  CPU-only
model check (`r2/probes/cpu_tree_model.py`, `r2/out/cpu_tree_model.txt`):
bf16 bit-exact on every shape tried -- single dims 33 ... 5000, column and
row, two and three reduced dims with kept dims between them; a single
sequential fold matched 8/16 at 33, 0 at 1000.  f16 single-dim reduces match
the model too; an f16 reduce over SEVERAL small dims does not always
(`cpu_multidim.py`: 9/15 at (4, 3, 2) over (0, 2); XLA:CPU emits a native-f16
loop there, bf16 a convert-wrapped f32 one) -- unmodelled.  It IS reachable
in a kernel (review round 5): an f16 accumulator over a COMPUTED operand
declines ("accumulator operand dtype f16"), but one whose operand is a
direct stacked-input slice (a kind-1 operand skips that check) runs the exact
chain, `xla_cpu_reduce` in f16.  Bit-exact vs XLA:CPU on every shape probed
(review round 5's `f16acc`: (4, 3, 2) over (0, 2), (40, 3, 2) over (0, 2),
(5, 3, 7), (33, 3), (6, 6, 3) over (0, 1), f16 and bf16; round 5's
`intacc` f16-*: (40, 3, 8) and (6, 3, 5) over (0, 2), (36, 3) over (0,)),
where main's f32 one-sum was 1-20 ULP off -- one seed per shape on an
unmodelled path, so `acc16-*` pins three of them (a kept dim between the
reduced ones, B > 32).
The post-kernel bias fold (`MslPlan::xla_cpu_reduce`) and the in-kernel bf16/
f16 register reduce (`TreeRegSum`) implement it.  f32 sums keep their
existing orders (reassociation-level, like the f32 fission sum).

## Fixed on the interpreted path too

`runtime/ops_elementwise.cc int_trunc_div` divided MAGNITUDES (a Stage 1
transliteration assuming floor_divide floors) and abs(INT_MIN) wraps:
`lax.div(int8(-128), 2)` answered 64 (XLA -64), and `lax.rem`, `//`, `%` with
it -- in every program, plain jit included.  Round 1 made it MLX's integer
`floor_divide` (= Metal's own `/`, which truncates); round 3 made both it
and the remainder XLA:CPU's (`elemental_ir_emitter.cc`
`EmitIntegerDivide` / `EmitIntegerRemainder`), as the kernel's `mj_div`
does: divide by a SAFE divisor (1 where the real one is 0, or -1 under
INT_MIN) and select -- x / 0 == -1 (all-ones unsigned), x % 0 == x,
INT_MIN / -1 == INT_MIN, INT_MIN % -1 == 0 (`int_safe_div`,
`int_trunc_rem`).  Probed per dtype on XLA:CPU (`r3/probes/idiv_probe.py`,
`r3/out/idiv-cpu{,-x64}.jsonl`: i8..i64, u8..u64; runtime, literal-zero and
provably-zero divisors; div, rem, `//`, `%`, divmod, fmod) and matched on
both Metal paths (`r3/out/a/idiv-*`, `r3/out/rv/divub-*`).  Round 1's change
had moved plain-jit INT_MIN / 0 from -1 (the magnitude spelling, = XLA:CPU)
to +1 and jnp's `INT_MIN // 0` from -2 to 0 -- restored with the rest: every
x / 0 is -1 now, `x // 0` is -2 for signed x != 0 and -1 at 0 // 0, as on
CPU.  Metal's `/` on its own answered -sign(x) for x / 0 at 32 bits and
narrower, all-ones unsigned for x != 0 and 0 for 0 / 0, 0 at 64 bits; and a
divisor the compiler could prove zero (`x / (x - x)`) was UB, folded to 0
in the kernel and to x in MLX's fused kernels.

`sign` on the interpreted path answered +0 for -0 (MLX's Sign is
`(x > 0) - (x < 0)`); it is now `where(isnan(x), x, where(x == 0, x * 0,
sign(x)))` -- a zero maps to itself, -0 included, as on XLA:CPU and in the
kernel (`mj_sign`).  The zero arm is `x * 0`, not `x`: Metal's compare
flushes an f32/bf16 subnormal (`x == 0` holds), and XLA:CPU (which flushes
denormals too) answers its SIGNED ZERO there, which the flushing multiply
gives; an f16 subnormal is no zero to either and maps to +-1.
`tests/test_elementwise.py::test_sign_specials` (plain jit) and the
`m0exact` sign cases of test_msl_semantics (both paths) check it.

A float -> i64 / u64 convert out of range wrapped on the interpreted path as
in the kernel (Metal's 64-bit conversions do not saturate; its 32-bit ones
do): `ops_elementwise.cc` kConvert now saturates float -> 64-bit converts
with a where-chain (NaN -> 0), x64-only -- no x64-off program has one.
`test_x64_integers` checks both paths against XLA:CPU.

## Also found (not fixed here)

* An admitted plan that `LowerMslPlan` cannot express fails the whole jit
  (UNIMPLEMENTED, e.g. "msl: hoisted op stablehlo.while") where the loop
  should fall back to the compiled-graph path (`LowerWhile`; review round
  6).  Round 6's stack-window decline removes the two known triggers; any
  later analyzer slip on that path would again be a hard user-facing error.
  Fix options: a dry `LowerMslPlan` at plan time, or `LowerWhile` dropping
  the plan.
* The interpreted path's start conversion (both plain jit and
  METALJAX_MSL=0): a constant u32 `dynamic_update_slice` start >= 2**31
  writes row 0 where XLA:CPU writes the last row, and under x64 a
  `dynamic_slice` with a 64-bit start outside the int32 range reads the
  wrong row (u64 / i64 2**40: row 0, CPU the last; i64 -2**40: the last,
  CPU row 0; u64 2**63 + 5: the last, CPU row 0).  The kernels follow
  XLA:CPU (round 6).  Follow-up: sign-extend and clamp in 64 bits, the
  unsigned clamp for DUS and runtime starts, the signed reading for
  constant DS starts (review round 6, `review6-regression/probes/uns6b.py`,
  `uns6d.py`, `uns6e.py`).
* MLX's own compiled int kernels (the METALJAX_MSL=0 path) fold through
  signed overflow the same way: `(x+1) > x`, `(x-1) < x`, `(x+100) > 100`,
  `(x+y) > x`, `max(x+1, x) == x+1`, a saturating add, the counter forms --
  wrong on the interpreted path, right in the kernel now.  MLX-fork item:
  spell Add/Subtract/Multiply/Negative on int32/int64 through the unsigned
  type in the Metal kernels and the compiled-kernel source generator (being
  handled by another workflow; the tests keep today's behaviour).
* `x * mask.astype(f32)` (multiply by a converted pred): XLA:CPU's
  simplifier rewrites it to `select(pred, x, 0)`, so a masked NaN / inf
  gives 0 and a masked -x +0 on CPU, IEEE arithmetic on both Metal paths
  (review round 3; the masked-loss pattern).  A plugin-lowering item being
  handled by another workflow.
* bf16 NaN payloads through a select: the kernel MOVES a bf16 NaN CONSTANT's
  bits (= XLA:CPU), the interpreted bf16 select canonicalizes it (39 elements
  of `const-nan0-select-bf16-map`); a bf16 NaN arriving from an INPUT is
  canonicalized by both paths (`select-bf16-vec`, docs/coverage.md's float-select
  behaviour).  f32/f16 constants are moved on both paths.  Decided (review
  round 3): accepted, inside the NaN exception (the `beyond` declaration).
* MLX's bf16 sum (the interpreted path) reduces in its own order: equal to
  XLA:CPU up to 32 elements (both sequential) and off past that, where
  XLA:CPU tree-reduces -- bf16 bias gradients at B > 32 read 1-2 ULP off on
  METALJAX_MSL=0 (the kernel is exact now), and the register-reduce widths
  above 32 likewise.  Not only under METALJAX_MSL=0: any plain `jax.grad`
  of a bf16 model with batch above 32 whose bias reduce stays on the
  compiled-graph path (review round 3: BEFORE, round 1 and final alike, 2-15
  of 16 elements at B = 40 / 100).  MLX-fork item (open): the same 32-wide
  tree in its bf16/f16 reductions, or the interpreted reduce spelled as
  `xla_cpu_reduce`.
* f32 `x / c` with a constant non-power-of-two divisor: both Metal paths
  divide exactly (IEEE); XLA:CPU folds `x / c` and `x / broadcast(scalar)`
  into `x * (1 / c)`, 1 ULP off the exact quotient on 15-70 % of values
  (`logs/jax0120/answers-1109`, q7 item B; no jax test breaks).  The
  inexact side is XLA:CPU's, and the fold is deliberately not mirrored.
  bf16 neg/abs flush subnormals, f16 neg loses a NaN's sign.  The interpreted
  path alone: f16 `x / 3` 1 ULP on 59508/65536 values (the kernel is exact).

## Open decisions

* f32 sums keep their existing order: one reassociated sum over all steps
  for fission accumulators, a sequential register reduce past 32 registers.
  ULP-level, unchanged since 0.2.0, inside the tests' f32 tolerance; making
  them XLA-exact is a per-step fold plus the 32-wide tree for f32 too, at the
  bf16 rows' measured cost (below).
* bf16 multiply + reduce matvecs (`sum(h[:, None, :] * W, -1)`, a (B, D, C)
  product) decline where no kernel mode holds the product: correct, slower,
  in no texmo configuration.  Teaching the coop dot emitter the
  product-rounding semantics would bring them back.
* MLX's bf16 reduction windowing on the compiled-graph path (above): an
  MLX-fork item.
* The view declines (rounds 3-4) leave correct bodies on the compiled-graph
  path, 6-23x slower than the WRONG kernels they replace (cost section;
  the vector broadcast-lead update stack 9.9x, a jax.grad training body
  with a transposed dot 2.0x).
  Most are inherently cross-lane -- a transposed dot or a lane-crossing
  register-reduce view needs another threadgroup's (lane's) values -- and
  cannot be one kernel without a grid-wide exchange; the scalar-mode state
  view could be re-emitted by staging the state through threadgroup memory
  (the 12x one), and the broadcast-lead stack by dropping the vector lane
  space's unit dims (next item).  None appears in texmo or topconfs.
* Round 5's declines, likewise correct and slower than the WRONG kernels
  they replace, in no texmo or topconfs loop: a counter-indexed read out of
  range 8.7x, a write that does not cover its carry 4.7x, a dynamic_slice
  of a transposed buffer 6.4x (cost section).  Each could be a kernel
  again -- a clamp in the read's index expression (one `clamp` per read per
  step, emitted only when the plan-time range check fails, so no measured
  kernel would change), the uncovered rows seeded from the carry's init
  (a copy into the output before the launch), a view-aware read leaf --
  should one ever matter; jax's own spellings never reach them.
* Round 6's two declines, also correct where the kernels they replace were
  WRONG, and in no texmo or topconfs loop (206/206 and 772/772 kernel
  sources unchanged), cost not measured: a window over written update-stack
  rows -- reached by plain jax (a nested `lax.scan` read back by
  `dynamic_slice_in_dim`); assembling the window from its parts would make
  it a kernel again -- and an accumulator over a mutated carry's row (the
  `allow_negative_indices=False` spellings only).
* Performance, not correctness: the vector lane space keeps unit dims in
  its Bshape, so a (B, 1, F) stacked value beside a (B, F) state runs B-fold
  redundant lanes (`k_unitys_vec`: 65536 threads for B = 256, every value
  ignoring the extra coordinate).  Dropping them as the coop space now does
  is a follow-up; whether that would change any texmo / topconfs vector
  kernel is unmeasured (round 4 left the vector lane spaces as they were,
  and the kernels identical).

## Cost (paired, interleaved ABBA, fresh process per cell, BEFORE vs final)

Logs: `logs/jax0120/mslbits/r1/out/paired-{synth,texmo,bf16}.jsonl` (round
1), `r2/out/paired-bf16-{B,R1R2}.jsonl` (round 2), `r3/out/paired-idiv.jsonl`
+ `paired-idiv-summary.txt`, `r3/out/identity-R3D.txt` (round 3),
`review4-regression/out/paired.jsonl` + `paired-summary.txt` (review round
4's runs), `r4/out/bench/paired-views-R4D.jsonl` + `-summary.txt`,
`r4/out/identity-R4D.txt` (round 4), `review5-regression/out/pairedB.jsonl`
+ `pairedB-summary.txt`, `review5-semantics/perf/intacc.jsonl` (review
round 5's runs), `r5/out/bench/paired5.jsonl` + `paired5-summary.txt`,
`r5/out/identity-R5B.txt` (round 5).

* Round 5 changed no generated kernel in the measured workloads:
  texmo-gate kernels 206/206 and topconfs 772/772 per precision (fp32 and
  forced bf16) byte-identical to round 4's binary, plan/decline narration
  identical, the same 43 deterministic texmo configs bit-identical
  (`r5/out/identity-R5B.txt`).  No measured loop has a counter-indexed row
  out of range or uncovered, a static start past the end, a dynamic_slice
  of a view, or an integer accumulator.
* Round 5's changed bodies, paired (3 reps, one lock hold per rep, fresh
  process per cell, arms BEFORE / r4d / final, ms_min; `r5/probes/
  bench5.py`, `r5/out/bench/paired5{.jsonl,-summary.txt}`):
  - an int32 accumulator `cnt + xs.sum(0)` (coop F = 64, B = 256, 512
    steps): final / BEFORE 1.00 (0.78 ms) -- round 4's binary retired the
    kernel at launch and ran 8.21 ms, 10.5x; at F = 4, B = 1024 (also a coop
    plan) 1.00 vs BEFORE, 24x faster than round 4 (8.70 -> 0.36 ms); the
    same bodies without the accumulator 0.99-1.00 (controls).  Review round
    5 measured round 4's cost at 9.1x and 5.3-6.9x (`perf/intacc.jsonl`);
  - an int32 cross-lane dot accumulator (F = 64, B = 256, 256 steps): 1.00
    (12.8 ms on every arm -- retired at launch before, declined now);
  - a counter-indexed read one row past the end (coop F = 64, B = 256, 512
    steps): declined, 8.7x (0.66 -> 5.72 ms); in range (control) 1.01;
  - a write covering 256 of 512 rows, all in range: declined, 4.7x (0.87 ->
    4.10 ms); every row (control) 1.01;
  - `dynamic_slice(M.T, (i, 0))` (coop F = 64, B = 256, 64 steps):
    declined, 6.4x (0.18 -> 1.19 ms);
  - a constant read past the end, now clamped at plan time: kernel kept,
    1.03 (1.005-1.032; the same kernel reading a valid row);
  - an update stack written at a constant row past the end (vector F = 3,
    B = 256, 512 steps): a kernel now, 0.097x -- 10.3x FASTER (6.62 ->
    0.63 ms; it declined, "partial stack write").
* Round 4 changed NO generated kernel in the measured workloads either:
  texmo-gate kernels 206/206 and topconfs 772/772 per precision
  byte-identical to round 3's binary (r3d),
  plan/decline narration identical, the same 43 deterministic texmo configs
  bit-identical (`r4/out/identity-R4D.txt`).  No measured loop has a dot
  view, a coop interior unit dim, an iota under one, a weight read per step,
  or a broadcast update stack.  (An intermediate build, r4b, that broadcast
  EVERY update stack's parts and dropped the coop lane space's leading unit
  dims too changed 27 topconfs kernels per precision and the kernels of 9
  texmo configurations -- lrnn residual stacks, batch-1 coop cells -- with
  equal semantics; both changes were narrowed to the forms that were wrong.)
* Round 4's changed bodies, paired against the pre-fix binaries' (WRONG)
  kernels (3 reps, one lock hold per rep, fresh process per cell, arms
  BEFORE / r3d / final, ms_min, final / BEFORE; `r4/probes/bench4.py`,
  `r4/out/bench/paired-views-R4D{.jsonl,-summary.txt}`):
  - `(h @ W).T` feeding a square coop state (F = 64, 512 steps): declined,
    9.5x (0.60 -> 5.76 ms);
  - `broadcast_in_dim(h @ W, (B, B, F), (0, 2))` stacked (F = 64, B = 16):
    declined, 6.2x (0.63 -> 3.89 ms);
  - stacked `hn[:, None, :]` in a coop cell (F = 64, B = 64): 0.136x -- 7.3x
    FASTER, the B-fold redundant threadgroups of the spurious (B, B) space
    gone (3.30 -> 0.45 ms);
  - the vector iota under a unit dim: 1.01 (index arithmetic only);
  - a weight also read per step, now not normalized (coop F = 64, B = 256):
    0.90 (0.85-0.97; the uncoalesced W^T reads cost nothing measurable at
    this width); the normalized control 1.00;
  - the vector twin of the stacked-unit form (unchanged spurious space): 1.00;
  - review round 5's runs of the same class (3 reps, BEFORE / r2b / r4d,
    `review5-regression/out/pairedB-summary.txt`, probe
    `review5-regression/probes/bench5.py`): the vector broadcast-lead
    update stack (`broadcast_in_dim(buf, (3, 2, B, F), (1, 2, 3))`, F = 3,
    B = 256, 512 steps; WRONG before, 98/216 and 138/288 elements in the
    `stackview-bidlead` cases) declined, 9.9x (0.70 -> 6.96 ms; per rep
    10.00, 9.87, 9.88; 9.95x vs r2b) -- it declines on "vec shape 3,1,256,3
    vs lane 3,1,256", the vector lane space keeping unit dims (open item);
    its sibling, the broadcast-mid stack, keeps a kernel on 768 lanes
    instead of 256: 1.02x (1.021-1.029); the jax.grad of a transposed-dot
    body (`sum(scan(tanh((h@W).T*0.5 + x))^2)`, square F = 64, 256 steps)
    2.0x (4.70 -> 9.47 ms; 1.98-2.03) -- before, the forward loop took the
    WRONG coop kernel and the backward one declined, now both decline;
  - kernels round 4 ADMITS where main declined or ran a spurious space:
    plain (B, 1, F) carries declined on main and round 2 ("vec shape B,1,F
    vs lane B,1" / "register axis mapped onto a lane coordinate") and are
    coop kernels now -- F = 8, B = 256 10.7 -> 0.41 ms (26x faster), F = 64,
    B = 256 5.45 -> 0.67 ms (8x); with a stacked `h[:, 0, :]` they ran
    vector over a (B, B) space (65536 lanes at B = 256): F = 8, B = 256
    4.51 -> 0.60 ms, its grad 13.1 -> 1.18 ms (review round 5, paired or
    narrated, 3 reps).  Checked against XLA:CPU at F in {4, 8, 12, 24, 32,
    64, 128}, B up to 256, fwd, grad, GRU gates (F, 3F), (B, 1, 1, F) and
    bf16: within f32 rounding and equal in error to METALJAX_MSL=0
    (`review5-regression/out/ustate*.npz`, probes `ustate.py`,
    `ustate2.py`).
* Round 3's view declines, measured by review round 4 against the same wrong
  kernels (2 reps): a scalar-mode state view (`h*0.5 + x + h[:, :1]*0.25`,
  a (256, 256) state, 512 steps) 11.8x (0.377 -> 4.46 ms); a lane-crossing
  register-reduce view (`h@W + x + sum(x, -1).T[..., None]`, (64, 64, 3),
  256 steps) 23.4x (0.161 -> 3.77 ms); the coop CSE-key fix, which keeps the
  kernel (`tanh(h@W*0.25 + h@W.T*0.125 + x)`, F = 64, B = 256) 1.43x -- the
  second dot is computed now.

* Round 3 changed NO generated kernel body in the measured workloads:
  texmo-gate kernels 206/206 and topconfs 772/772 per precision (fp32 and
  forced bf16) byte-identical to round 2's binary, plan/decline narration
  identical; texmo outputs on fixed inputs: the 43 deterministic configs
  bit-identical, the other 63 NONDET (they differ between two BEFORE runs
  too).  The kernel header gained the `mj_div` overloads (unused inline
  functions; no body calls them unless the loop divides integers).  So the
  view declines (scalar state views, register-reduce views, DUS views) and
  the coop CSE key cost nothing there: no texmo or topconfs loop has one.
* Integer divide / remainder matched to XLA:CPU (round 3; paired, 3 reps,
  one lock hold per rep, cells back to back; BEFORE = main cf79b7a, whose
  interpreted divide still divided magnitudes; R2B = round 2, plain
  floor_divide; ratios are final / arm, medians of the per-rep ratios):
  - plain jit, one divide or remainder over 4M / 16M i32, u32, i8 elements
    (memory- and dispatch-bound): 0.99-1.02 against both;
  - jnp `//` 1.00-1.01 (one rep 1.05), jnp `%` 1.05 (1.04-1.12);
  - index math `i // 37, i % 37` over 4M, as two separate sums: 1.11 vs
    round 2, 0.81 vs BEFORE; but fused into ONE expression
    (`iota // 129 + (x*0 + iota) % 129`, review round 4, 6 reps): 1.37x vs
    BEFORE (1.32-1.42), 1.66x vs round 2 -- 11 dispatches where BEFORE needs
    9 and round 2 8 (`review4-regression/out/diag-p_idx_i32-*.log`);
  - a chain of 8 dependent divides in one jit: 2.42x vs round 2, 1.05x vs
    BEFORE -- the safe divide is six elementwise ops on the dividend's path
    and four scalar constants, and MLX's fusion stops at depth 11 / 24
    inputs (`compile.cpp`), so the chain splits into 14 kernels where
    round 2's needed 6 (BEFORE's magnitude spelling: 12); a chain of 4
    with a runtime divisor (review round 4, 6 reps): 1.16x vs BEFORE
    (1.14-1.20), 2.39x vs round 2 (9 dispatches; BEFORE 8, round 2 4);
  - a second fused index-math form (review round 5's `p_rowcol`,
    `(x % 4096) * 3 + x // 4096`, constant divisors, 4M i32): 1.35x vs
    BEFORE (1.34-1.37), 1.40x vs round 2 -- the constant-divisor fast path
    below would cover it entirely; review round 5 re-measured the fused
    `iota // 129 + iota % 129` at 1.40x / 1.69x and the chain of 4 at
    1.17x / 2.47x (the numbers above within noise);
  - msl_scan kernels, a runtime divisor (`mj_div`): i32 1.03-1.07, u32
    ~1.01, four divides per step 1.09-1.10; a constant divisor 1.00 (the
    select folds away).
  These are plain-jit (interpreted-path) numbers on round 3's binary; round
  4 did not touch the interpreted path.  No texmo or topconfs program has an
  integer divide, remainder or sign (review round 4 lowered all 444
  topconfs chunks and read the 106 texmo-gate modules: 0).  Ideas for
  later, if the overhead matters: a constant-divisor fast path in the
  interpreted lowering (a splat-constant divisor other than 0, and other
  than -1 for a signed type, needs no guard: plain floor_divide is exact
  there, and that is the common index-math form -- it would restore round
  2's speed for it), an INT_MIN guard that does not sit on the dividend's
  path (it lengthens every chain), constants shared across divides, or
  XLA's integer divide as one fused primitive in the MLX fork.
* Rounds 0-2.  Generated kernels: byte-identical BEFORE (merge9) vs final
  for all 206 texmo-gate kernels and for 770 of the 772 kernels of the 223 fp32 and 223 forced-bf16
  topconfs each, with identical plan/decline narration (`r2/out/srccmp-*.txt`).
  The two that differ per precision are the slstm rows tc217 / tc218 (the
  relu constant form, `mj_log1p`, `mj_max<T>` -- the intended fixes): fp32
  tc217 1.003, tc218 1.004 (review round 2's paired runs).  Round 2 changed
  no kernel source at all (r1e vs final: 772/772 and 206/206 identical).
* texmo gate on fixed inputs: the 43 deterministic configs bit-identical
  BEFORE vs final; the other 63 differ run to run on the same binary (GPU
  scatter-add order; every one NONDET between two BEFORE runs).
* 9 msl-heavy texmo-suite rows: geomean 1.003 (0.997-1.003; db12 one rep
  1.074, the others 1.000).
* bf16 topconfs (exact accumulators: per-step folds instead of one f32 sum).
  About half the recurrent bf16 rows pay ~+1.5-2.5 %, measured MODE-MATCHED
  (review round 3, `review3-regression/out/paired-bf16{,-b}.jsonl`: both
  arms switch between two timing modes on some rows, and a ratio is only
  taken between cells in the same mode): tc009 ~1.02-1.03 (slow mode 1.024,
  per rep 1.019-1.032; fast mode 1.02-1.05), tc040 (b1 l2048) 1.024 (5 reps,
  1.022-1.026), tc212 (b512) 1.019, tc025 (b2 l4096) 1.013-1.017, tc194
  (b256) 1.016, tc217-bf16 1.015, tc218 (b256 l128; its kernel also changed,
  above) 1.015, tc033 1.010-1.015, tc034 1.013, tc038 1.013, tc046 (b64)
  1.007-1.012, tc211 1.009, tc027 ~1.008 within its slow mode; tc042,
  tc215, tc041, tc219, tc178, tc184, tc062, tc175, tc016, tc203 and the
  b>32 rows tc007, tc056, tc106, tc112, tc125, tc141, tc148, tc158 at
  0.995-1.008.  All of it is round 1's exact accumulation: round 2's tree
  reduce adds 0.999-1.002 (R1 vs R2 on tc040, tc194, tc212, tc217, and
  tc007, tc046, tc106, tc141, tc218 in `r2/out/paired-bf16-R1R2.jsonl`),
  and round 3 changed no bf16 kernel source (below).
* Realistic memory-bound bodies whose spelling changed (relu/clip/softplus/
  elu/log1p/sign scalar, relu coop fwd+grad, fnv-hash, int/bool masks,
  concat, bf16 in-lane dot, u32/i32 divide): 0.98-1.02.  The integer divide
  is a kernel again (round 0 declined it: 8.2x).  bf16 RNN gradient bodies
  (exact fission): 0.95-1.01.
* ALU-only synthetic chains (the price of the right answer, fixed anyway):
  log1p x4/step 2.19x (the Goldberg divide; the old `log(1+x)` was wrong);
  i32 LCG + `c + 7 > c` select 1.73x (BEFORE folded the compare through UB);
  xor/and/or/mul u32 1.34-1.69x (BEFORE's logical `!=` folded the chain);
  float sign 1.33x; max/min with two computed operands 1.13x (the NaN test);
  expm1 1.02x; max/min against constants 1.00x.
* bf16 multiply + reduce matvecs (`sum(h[:, None, :] * W, -1)`) now decline
  where no mode holds the (B, D, C) product in registers: correct, on the
  compiled-graph path.  No texmo configuration contains one (narration sweep).
* float -> 64-bit converts (both paths) and the bf16/f16 register-reduce
  tree past 32 registers: no topconfs or texmo kernel contains either.

## Tests

`tests/test_msl_semantics.py` (+ `tests/msl_cases.py`): 1017 cases plus an
x64 test and a raw-StableHLO test, each case in a child process (one per
case-name group) whose narration must show the expected mode (or the
decline) and no failed kernel build or run-time kernel failure ("msl_scan
kernel ... failed"), compared element by element with XLA:CPU and with
METALJAX_MSL=0 under the rules above.  Inside an accepted class the kernel
must equal METALJAX_MSL=0 at EVERY element of the class -- also where the
interpreted path alone leaves XLA:CPU -- unless the case declares the class
in `beyond` (the bf16 NaN-constant selects and the identity-fold cases,
kept as decided); the failure message names the item.  The tie class
applies only at elements whose operands are opposite zeros (a tie-mask
program run on CPU); FTZ is checked one way only.  `m0exact` cases
(integer divide and remainder, sign) hold METALJAX_MSL=0 to XLA:CPU too,
NaN against NaN excepted.

Round 3 added the integer x / 0 cases in every harness (runtime, literal
and provably-zero divisors, a mixed table with INT_MIN / 0, 0 / 0 and
INT_MIN / -1, a carried quotient; rem / `//` / `%` at 0), `sign-sub-*`
(subnormals), the view cases (`stview-*`: the review-3 forms of a scalar
state read through a view must decline and be exact, the lane's-own-element
forms keep the kernel; `wview-*`: one weight at two views, coop and
vector; `rrview-*`: register reduces transposed / broadcast across lane
dims), the reviewer's tree cases (`acc-dbtree2d-40x40`,
`acc-dbtree-dims02-B{8,40}`), x / 0 at 64 bits in `test_x64_integers`, and
`test_dus_into_carry_view` (raw modules, a child process: the transposed
target segfaulted the pre-fix binary).

Round 4 added 80 cases in six groups, every value integer or dyadic (bit
for bit): `dotview-*` (31: `(h @ W).T` as the state, as the stacked output,
beside `h @ W`, under tanh, at F = 8, 16 and 32 -- F = 32 takes coop with no
vector retry, so its narration is the coop check's own -- a bf16 one,
`swapaxes` of a 3-D state, `broadcast_in_dim` between lane dims with and
without a multiply in vector / coop / coop B = 8 / coop F = 32, a trailing
broadcast, the jax.grad of a transposed-dot body, a batched dot over a
(B, 1, F) state; controls: the vector twin, the untransposed / unswapped /
leading-broadcast forms, a mid broadcast whose size is not B);
`unitlane-*` (22: stacked `[:, None, :]` of the new state, of an
elementwise of the old one, of a dot, of a dot alone, `[:, None, None, :]`,
at coop B = 2, 4 and F = 16, a bf16 one, a (B, 1, F) state at B = 2 and
B = F; controls: a leading unit dim, a stacked view of the input only, a
(B, 1, F) read, the vector twin); `iotalane-*` (11: `arange(B)` and
`broadcasted_iota` over (B, 1, F) and (B, 1, 1, F); controls: no unit dim,
a leading one, the iota on the feature axis); `wnormrd-*` (9: `h @ M.T` +
a row of M in a while_loop, coop / vector / coop16, bf16, the two-layout
form; controls: `h @ M` + row, `M.T` alone, the row alone); `stackview-*`
(5: a broadcast update stack, inserted dim after / in front of the stack
axis; control: the plain stack) and `stackunit-*` (2: the unit dim inserted
inside the stack -- the planner crash; its own group, so a crash takes no
other case with it).  `tests/test_elementwise.py::
test_int_div_by_zero_subbyte` (int4 / uint4 / int2 / uint2, every pair:
div, rem, `//`, `%`, as the narrow type and converted in-program) pins the
sub-byte answers, uint4 / uint2 all-ones through the storage regrid.

Round 5 added 112 cases in five groups (integer or dyadic values, bit for
bit; scalar `map` F = 3 B = 2, vector F = 3 B = 4, coop F = 8 B = 2 unless
named): `bounds-*` (75: a raw while_loop with `allow_negative_indices=
False`, T = 4, a 6-row buffer unless noted -- reads past the end, negative,
reversed past the end, stride 2, start 3, a constant past the end (now
clamped: a kernel); writes covering 4 of 6 rows, past the end, negative,
reversed partial, stride 2 out of range and in range (8 rows), start 2 on
4 and on 6 rows, a constant row of 6, a constant past the end -- each in
the three modes; controls: in-range reads (from row 0, ending at the last
row, reversed, start 2, a constant), writes of every row forward,
reversed, from start 2, and a one-row carry at a constant), `bview-*` (12:
a dynamic_slice of M.T, M[1:], a broadcast row, per mode; control: a
contiguous reshape), `stackclamp-*` (4: an update stack read and written
at constant rows past the end, vector; control: in range), `intacc-*` (18:
i8 / u8 / i32 / u32 reduce accumulators over a stacked input in a no-dot
body (a coop plan: any accumulator makes the plan coop or vector, scalar
mode never carries one), vector and coop; jnp's `xs.sum(0)` on int32 in
each; a two-term i16; an i32 and an i8 cross-lane DOT accumulator, which
decline) and `acc16-*` (3: f16 / bf16 accumulators over a (40, 3, 8)
stacked input reduced over (0, 2), f16 over (36, 3) over (0,)).

Round 6 added 116 cases in four groups (integer or dyadic values, bit for
bit): `stackwin-*` (66: windows over a two-row DUS stack -- two rows, their
sum, a column window at offsets 0 and 1, a batch window, a clamped
two-row start --, over an unrolled `fori_loop`'s stack and over jax's own
nested `lax.scan` (two rows, a column window), each also feeding the
carried state (`-state`), in scalar F = 4 B = 2, vector F = 4 B = 4 (which
plans coop) and coop F = 8 B = 2; controls: one written row, an unwritten
row, a nested scan's row), `accmut-*` (24: accumulators over a counter-
indexed read of a state (f32 and int32), of a state beside a pass-through
in a cross-lane dot, of a second state, of a stacked output written
reversed / read reversed / both forward, per mode; control: a pass-through
read), `bview-ok-*` (9: `M[:4]`, a unit-dim reshape and `expand_dims`,
per mode -- the kernel kept) and `uclamp-*` (17: static dynamic_slice
starts u32 0xFFFFFFFF, 2**31 + 5, u16 40000, u8 200 per mode; an update
stack written at u32 0xFFFFFFFF and one read there, vector; control: an
in-range u32).  By value (`r5/tools/valcls.py`): main is wrong on 64 of
them and fails 8 more programs outright (UNIMPLEMENTED), round 5's binary
wrong on 63 + the same 8 and declines the 9 prefix views; the final binary
is wrong on none, and its 31 controls pass on main.

On the pre-fix binary (main cf79b7a) 588 cases + 18 other tests of the two
files fail (x64, DUS, INT_MIN 3, x / 0 6, sub-byte 4, sign 3); the 313 that
pass there carry a `control-` id.  Of round 5's 112, main fails 65: 61 by
value (bounds 48, bview 9, the stack read past the end, acc16 3) and 4
otherwise (the two integer dot accumulators retired at launch, and
`stackclamp-oob-write` / `-big`, which declined there -- right by value --
and pin the mode of a kernel admitted now); its 47 controls pass there.
On round 4's binary (r4d) 78 of them fail: 58 by value (bounds 48, bview 9,
the stack read), 18 integer accumulators retired at launch (the 16 reduce
controls, the 2 dots) and the two mode pins; the acc16 cases pass there
(round 1's exact chain fixed them).  On round 3's binary (r3d), for the
round-4 cases: 61 fail -- every round-4 case but its controls and
`wnormrd-MT+M+row` (wrong on main only through round 3's CSE fix); by
value 59, since `unitlane-state-mid-f32-coop` / `-coop8b` were right on
every old binary (a vector kernel or the compiled-graph path) and pin the
mode of the coop kernel admitted in round 4 -- and 60 by value on main
and on r2b.  The sub-byte test passes on r3d (round 3 fixed it; it fails
on main).  On round 2's binary (r2b), for the round-3
cases: 96 cases + x64 + DUS fail: sign 12 (`m0exact`: the interpreted
sign(-0)), integer divide 60 (x / 0 on both paths, the literal-zero
decline, provably-zero divisors, `//` at 0), `stview` 14, `wview` 5,
`rrview` 5 -- every view case WRONG in value there except
`stview-vec-from-row0`, which was NONDETERMINISTIC on the old binaries
(eight lanes each stored their own value into one state element: right on
one run, `r3/out/valcheck-R2B.log`; 8/8 wrong on review round 4's) and is
declined now.
`tests/test_elementwise.py`: `test_int_div_rem_at_int_min` (plain jit,
div/rem/`//`/`%` at INT_MIN, i8/i16/i32) fails on the pre-fix binary;
`test_int_div_by_zero` (plain jit, i8..u32: div, rem, `//`, `%`, divmod,
fmod over runtime, literal and provably-zero divisors, vs XLA:CPU) and
`test_sign_specials` (plain jit, the signed zeros, subnormals, NaN) fail on
the pre-fix binary and on round 2's; `test_int_div_by_zero_subbyte` fails
on the pre-fix binary.
