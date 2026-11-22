# Pooling size cap (0.12.0 release item, 2026-11)

Gap review 2026-11-11 (`notes/gap-vs-jax-0.12.0.1-2026-11-11.md`, 4.1 / 7.2);
Oleg: "Let's fix pooling cap."  Logs, probes and tables:
`~/.cache/metaljax-bench/logs/jax0120/pool/`.

## What was wrong

Every reduce_window arm except the cumulative peephole MATERIALIZED its
windows: base-dilate, pad, one `as_strided` view of shape
`[out..., window...]`, copied contiguous (an MLX strided-reduce workaround),
then reduced over the flattened window axis.  The copy is `out x window`
elements, so the lowering declined above 2e8 of them (`kWindowMax`, from
Stage 1's `_WINDOW_MAX`): UNIMPLEMENTED "reduce_window materialization too
large".  select_and_scatter (the max-pool gradient) built the same view with
NO cap.

Reproduced on BEFORE (`frozen-j012-merge12-0a7110e4`,
`logs/thresholds-BEFORE.log`), compile-only bisection:

| program | last batch that compiled | XLA:CPU |
|---|---|---|
| ResNet stem 3x3/2 SAME max pool, (B,112,112,64), fwd and grad | 110 | computes |
| same, avg pool fwd / grad | 110 / 27 | computes |
| VGG 2x2/2 VALID max or avg pool, (B,224,224,64), fwd / max grad / avg grad | 62 / 62 / 15 | computes |
| global 7x7 avg as reduce_window, (B,7,7,2048), fwd / grad | 1992 / 40 | computes |

The avg-pool gradient hits the cap ~4x earlier because its transpose is a
stride-1 window sum over the (interior-padded) cotangent: input-sized output.

## The family (step 1 map)

Size-dependent declines: exactly one, `BuildWindowPlan`'s cap.  Programs that
reached it, on this platform (jax 0.12.0.1):

* `lax.reduce_window` with a monoid body (max / min / add / mul; and / or on
  bool): every pooling forward (`stax.MaxPool/AvgPool/SumPool`, flax/haiku/
  equinox pools -- all `lax.reduce_window` with 1s on batch/channel dims);
* the avg-pool VJP: `lax.pad` (interior) + a stride-1 `reduce_window` sum;
* the max-pool JVP: `select_and_gather_add`, which jax lowers on non-CPU/GPU
  platforms as a VARIADIC reduce_window with a `(ge, select, select)` body
  (`MatchSelectGather`, mode 1);
* the max-pool VJP: `select_and_scatter_add` -> `stablehlo.select_and_scatter`
  (jax pads the operand itself only on cpu/gpu; here the padding rides on the
  op) -- uncapped, but the same materialization;
* generic / variadic bodies (cumlogsumexp, the generic reduce_window JVP,
  user bodies): mode 2.

Not reached by any window arm: cumsum/cumprod/cummax/cummin (the scan
peephole -- jax 0.12 lowers every cumulative reduction as a reduce_window,
`cumred_reduce_window_impl`, on every platform), unit windows and rank-0
windows (static folds).  The COST WALK must agree: the first candidate's
`BlockCost` charged every reduce_window through the window decision,
cumulative scans included (a length-n cumsum as an n-element fold or an
n x n slabbed copy), which moved compile decisions of programs with no
pooling at all -- a while loop around a 262144-long cumsum went from one
flush per 64 iterations to one per 4, +21 % wall time (review 1).  Since
round 1 `WindowOpDecision` answers for the cumulative pattern first
(`MatchCumulativeWindow`, shared with the lowering) and charges a
one-element window nothing: the cost of these ops is the 0.12.0
candidates', exactly (`tests/test_pooling.py`
`test_cumsum_cost_does_not_depend_on_its_length`; review 1's probe gives
`cost=54 ... period=64` on BEFORE and dev5 (`logs/r1/cumcost-*.log`), and
on BEFORE and fix4 paired in one lock hold, 14.68 / 14.76 ms vs 14.74 /
14.70 ms per call (`logs/r2/cumcost-{BEFORE,fix4}-{3,4}.log`).

## The design

`DecideWindow` (metal_lowering.cc) picks per op, statically:

1. **Monoid reduce_window -> FOLD** (tape mode 5).  One strided slice of the
   (dilated, padded) operand per window offset, combined elementwise.
   SEQUENTIAL in row-major window order up to `METALJAX_WINDOW_FOLD_MAX`
   (64) window elements; past that SEPARABLE (one dimension at a time, the
   one that shrinks most first: sum(wd) combines instead of prod(wd)); a
   window dimension longer than 64 folds by DOUBLING (`doubling_fold`: the
   fold of 2m consecutive elements is two folds of m, the result combines
   the S_m of every set bit of w -- 2 log2(w) combines, at stride 1, then
   one strided slice).  Inside a compiled graph MLX fuses the slices'
   combines.  Nothing of size `[out x window]` exists for any monoid.
2. **select_and_scatter's select -> FOLD**: XLA's own loop (the first
   element selected; a candidate replaces it wherever `GE(selected, cand)`
   (`LE` for min) does not hold) carrying the winning window index, then the
   unchanged scatter.  Sequential up to 9 window elements
   (`METALJAX_WINDOW_SELECT_SEQ_MAX`; exact XLA semantics, NaN included);
   past it separable, last dimension first, carrying the row-major window
   index (same winner on ordered data: first maximum in row-major order),
   for window dimensions up to 64.
3. **select_and_gather_add (the max-pool JVP) -> FOLD** too (round 1; it
   was the slab arm's main customer): XLA's fold of jax's
   `(ge, select, select)` reducer -- the accumulator pair starts at the
   inits, a candidate pair replaces it wherever `GE(acc_key, key)` does not
   hold.  Sequential up to 9 elements, separable past it (last dimension
   first, the inits folded last, where they win only if GE holds against
   the window's winner -- which is where they would have stayed as XLA's
   first element), for window dimensions up to 64.  Holes (padding,
   base-dilation gaps) hold a key no element loses to (-inf / +inf, in the
   storage type, which has them even on the emulated f8 grids), so a hole
   never wins against data.  EXACT against XLA:CPU on NaN data only for the
   SEQUENTIAL fold (windows of <= 9 elements) and only without holes.  Two
   NaN differences remain (round 2 corrects round 1's "one difference"),
   both strict xfails in `tests/test_pooling.py`:
   * the SEPARABLE fold (windows past 9 elements: 5x5, 7x7, the global 7x7
     pool) picks a different pair than XLA's sequential loop wherever a
     window holds a NaN, padding or not -- exactly as the separable VJP
     select does.  Review 2's probe (`review2-regression/probes/nanjvp.py`,
     tangents that differ from CPU): 5x5/1 VALID 738 / 1718 of 4576 at
     2 % / 10 % NaN, global 7x7 59 / 120 of 256 -- BEFORE (an argmax over
     the materialized windows) 1089 / 2869 and 85 / 199, so FIX is closer
     to CPU on every row, not exact;
   * holes: XLA:CPU skips them, so a window whose data ENDS in a NaN
     followed by holes keeps the NaN's pair on CPU and the hole's here
     (3x3/2 SAME: 6 / 56 of 2304 at 2 % / 10 % NaN).  Much more frequent
     under base dilation, where holes sit between and after the data
     (review 2: 24 of 780 off on a 3x3 base-dilated window, BEFORE 39).
   Ties: on VALID windows both folds pick the first maximum in row-major
   order, as XLA:CPU does.  With padding, XLA:CPU's own tie order is
   shape-dependent (a rank-4 (1,2,2,2) window with strides (1,1,2,1), SAME:
   Metal equals a row-major-first-max, holes-skipped reference exactly,
   CPU differs from it on 16 outputs, `review2-semantics/logs/
   dbg_rank4ties-fix3.log`); "exact on ties" is a property of particular
   geometries on CPU's side.
4. **Everything else materializes**: generic / variadic bodies, a select
   with a window dimension past 64, the skip-holes prototype, every fold
   turned off.  Up to `METALJAX_WINDOW_ONE_PIECE_MAX` (2e8 elements, the
   old decline threshold) in ONE piece, traceable, exactly as BEFORE.  Past
   it in SLABS (`PlanSlabs`) of at most `METALJAX_WINDOW_SLAB_BYTES`
   (64 MiB) along the largest output dimension, each slab an `as_strided`
   view of the same contiguous padded operand at an element offset, and
   such an entry is IMPURE (`WindowIsSlabbed` in `BlockIsPure`): it never
   enters a compiled graph -- and neither does any other op of its block,
   which runs op by op, and the executor evaluates every slab's result
   before it builds the next (`over_slabs`), so one slab's window copy is
   alive at a time.  (Round 0 built every slab into one lazy graph joined by
   a concatenate: all slabs were alive at once, compiled and eager, and the
   "slab bound" was not real -- review 1.)  Past 2e8 this is NEW behaviour
   for the programs that declined before (monoids never get here; generic
   and variadic bodies, the select_and_gather_add argmax), but NOT for
   select_and_scatter with a window dimension past 64: it had no cap on
   BEFORE and compiled in one piece, unbounded.  It now slabs and its
   enclosing block runs op by op (review 2's `sas_wide_s1`, grad of
   sum(maxpool(1x96x1, stride 1)) on (16, 4096, 64): `main: pure=1 ...
   compile=1` on BEFORE, `pure=0 ... compile=0` on FIX; standalone 43.3 ->
   42.8 ms, 0.99x over 3 reps -- neutral alone, but in a larger program
   every op of that block loses fusion).  Kept: BEFORE's one piece there is
   a window copy past 0.8 GB (2e8 x 4 B) with no memory bound at all.
   A slab's results are held twice at the end (the evaluated parts and
   their concatenation): just past the cap a 1-D generic body grows MORE
   than one piece did (logaddexp, window 2: N = 1e8+1 one piece 2513 MB,
   N = 1e8+2 slabbed 2773 MB, review 2); stem-shaped bodies grow less
   (generic 3x3/2 B64 one piece 1894 MB vs B128 slabbed 1566 MB).  The
   governor's estimate counts the 2 x results.
5. **Negative padding** fell out: the executor crops the negative sides
   (`mx::slice`) before padding the positive ones.  It no longer declines
   (both reduce_window spellings; select_and_scatter keeps its decline --
   jax never emits one).
6. **Op by op, small sequential monoids materialize** (round 2).  An eager
   sequential fold dispatches a slice and a combine per window offset (18
   kernels for 3x3, where the materializing arm takes ~4): review 2 measured
   the eager 3x3 avg-pool gradient 1.14x slower than BEFORE.  When the
   entry is NOT traced (METALJAX_COMPILE=0, an impure block) and the window
   copy is at most `METALJAX_WINDOW_EAGER_ONE_PIECE_BYTES` (8 MiB), the
   executor runs mode 0's one-piece materialization instead.  Bit for bit
   the compiled fold for every monoid case of the test matrix but one: a
   COMPLEX product (MLX's prod rounds it differently from the sequential
   multiply), which keeps folding (`test_eager_one_piece_is_the_fold_bitwise`).
   Compiled graphs always fold.  SIGNED ZEROS are the one value-preserving
   exception that stays (review 3): where a float max / min window holds
   both -0 and +0, the fold (an elementwise max per offset) and MLX's max
   reduce may return different zeros, so op by op and compiled runs of the
   same program can differ in the SIGN of a zero output (fix4: 12 of 14
   signed-zero max / min outputs in review 3's `sem4.py`, e.g. 282 of 540
   elements on 3x3/2 SAME; 4 float4_e2m1 max outputs likewise).  The
   values are equal, and Oleg's standing decision is that the zero sign of
   max / min gets no fix, so float max / min keep the one-piece path:
   `test_eager_one_piece_signed_zeros` requires equal values (each other and
   XLA:CPU) and pins the bit difference as a strict xfail that raises only on
   it (the eager fold, cap 0, is the compiled fold bit for bit there too).
   BEFORE computed every window with MLX's reduce, compiled or not, so its
   two runs agree; the compiled fold changed the zero sign against BEFORE on
   14 of review 3's outputs.  Neither matches XLA:CPU's zero signs: about
   half the outputs bit-equal on every arm (CPU returns -0 for 6 of 540
   elements on 3x3/2 SAME, Metal for ~255) -- the same RATE on BEFORE and
   FIX, not the same outputs.
7. Corners (round 1): a window dimension < 1 declines at lowering (the
   spec and jax forbid it; the folds would have nothing to start from); an
   EMPTY operand dimension base-dilated stays empty (it went negative, and
   the result came back [0, n] for [1, n] -- pre-existing).

The knobs (METALJAX_WINDOW_FOLD_MAX, _SELECT_SEQ_MAX, _ONE_PIECE_MAX,
_SLAB_BYTES, _EAGER_ONE_PIECE_BYTES) are internal (tests and A/B), not in
the README env table.

### Summation order

The sequential fold adds in row-major window order from the first element
and folds the init last -- which is, bit for bit, what BEFORE's MLX row
reduce over the materialized window did: on 84 outputs (7 pool shapes x
f32/bf16/f16 x max/avg x fwd/grad, `logs/bits-*.npz`, `probes/bits.py`)
FIX is bit-identical to BEFORE on 78, every max and max-gradient output
among them (sequential and separable select alike); the 6 that differ are
the 31x31 average pool's, a separable sum.  Neither is bit-equal to XLA:CPU for f32 sums
(CPU's order depends on the shape: 2x2/2 pools are `(a+b)+(c+d)`, 3x3 and
5x5 stride-1 are sequential, strided 3x3 and 7x7 something else; BEFORE and
FIX both match CPU on 24-100 % of f32 outputs, max |rel| <= 3.5e-7, and 6 %
/ 1.1e-6 on 31x31).  f16 / bf16 window sums: XLA:CPU rounds per step (the
2x2 sum is bit for bit the sequential 16-bit fold); an f32-accumulated
variant matched only 67 %, so every type folds in its own precision.
16-bit windows past 64 elements change order with the separable fold, for
sums AND products: review 3 measured f16 9x9 against BEFORE, sums 929 and
products 1671 of 1938 outputs different (max abs 0.094 on the product),
both within the f16 tolerance of XLA:CPU.
max / min / and / or / integers are exact either way (max / min up to the
sign of a zero, design item 6).

### Memory

* monoid fold: the padded/dilated operand (only when padded or dilated;
  slices are views) + O(result) accumulators -- no `[out x window]` term.
  The separable fold adds one intermediate no bigger than the padded
  operand, a doubling dimension two more.
* select folds: + an int32 winner index per output (select_and_scatter;
  separable: per intermediate element); select_and_gather_add: both
  operands' padded copies + two accumulators and a mask.
* materializing arm, one piece (<= 2e8 elements): BEFORE's own footprint.
* materializing arm, slabbed (> 2e8 elements): padded operands + ONE slab's
  window copy and what the body makes of it + the slab results and their
  concatenation.  A generic body run op by op holds ~8 slab-sized
  temporaries (logaddexp: 8.0x the slab, measured at 16 and 64 MiB), so
  ~0.5 GB in flight at the 64 MiB default.  Bounded by max(slab, one index
  of the slab dimension).
* an EAGER evaluation admits that estimate to the memory governor
  (`governor_admit`, kExecute) when >= 64 MB (generic bodies at 8x the
  slab), so a request over the hard line is a clean RESOURCE_EXHAUSTED; a
  slabbed entry is always eager, so it is always admitted.
* a TRACED (compiled) fold entry is never admitted, and `BlockBytes`
  charges only declared results, so the governor does not see a compiled
  fold's O(operand) transient: a compiled program can run past
  METALJAX_MEM_BUDGET_MB without an error (review 2, fix3: max-pool JVP
  stem B256 under a 4 GB budget peaks at 5.6 GB; avg-pool gradient B128
  under 2 GB at 3.56 GB).  Pre-existing -- BEFORE's one-piece path does the
  same and worse where it compiles at all (JVP B100 under 1.6 GB: 3.88 GB
  on BEFORE, 2.39 GB on FIX) -- but the reach is new: shapes that declined
  now compile with this invisible ~1.5x-the-inputs transient.  "Clean
  RESOURCE_EXHAUSTED on the compiled path" holds for the slabbed op (which
  is never actually compiled), not for the folds.  Follow-up after 0.12.0:
  charge a fold entry its prepared-operand bytes in `BlockBytes`.

Round-1 measurements (review's `memsem.py` = whole-program growth of
phys_footprint lifetime max over the footprint once the inputs are on the
device, first call included; `probes/mem_r1.py` = the test's child, growth
of one call after a warm-up; `logs/r1/memsem/`, `logs/r1/mem/`):

| program | window copy | BEFORE | round 0 (fix2) | round 1 |
|---|---|---|---|---|
| max-pool JVP, stem B64 (memsem) | 0.9 GB | 1716 MB | 1765 MB | 769 MB |
| max-pool JVP, stem B128 (mem_r1) | 1.7 GB | declined | 2924 MB | 994 MB |
| max-pool JVP, stem B256 (memsem) | 3.5 GB | declined | 6345 MB (eager 6344) | 2408 MB (eager 4413) |
| logaddexp 3x3/2, stem B64, one piece (memsem) | 0.4 GB | 1893 MB | 1943 MB | 1893 MB |
| logaddexp 3x3/2, stem B256, slabbed (memsem) | 1.8 GB | declined | 7100 MB | 2528 MB (eager 2528) |
| logaddexp 3x3/2, B64, slabs forced at 64 / 16 MiB (mem_r1) | 0.4 GB | -- | -- | 797 / 441 MB |
| sum 1x65 window, B32 (mem_r1) | 2.0 GB | declined | 2153 MB | 265 MB |
| sum 1x65 window, B64 (memsem) | 4.2 GB | declined | 4671 MB | 880 MB |

(memsem growth includes the first call's init, ~250-400 MB at these sizes.
Round-1 cells are the dev4 / dev5 arms: dev5 -> fix3 changed only the
empty-dimension clamp, comments and tests, none of which these shapes
reach; the test's three cases are re-checked on fix3 by the pytest run.)
Clean OOM: the slabbed logaddexp at B256 under METALJAX_MEM_BUDGET_MB=2600
fails with RESOURCE_EXHAUSTED at its own admission, compiled (the entry
makes main eager) and eager alike ("would hold 3.3 GB ... needed 1.6 GB
more"); the eager max-pool JVP at B256 under 3500 likewise ("needed 4.3 GB
more" -- the eager fold's real growth is 4.4 GB); round 0 let the 1x65 sum
reach a 4.9 GB footprint under a 2000 MB budget.

Round 0's table for the pooling forward / gradient programs (unchanged
code paths in round 1; `logs/mem/summary.txt`, `probes/mem.py`):

| program | in / out MB | BEFORE growth | FIX growth |
|---|---|---|---|
| stem max fwd B100 | 306 / 77 | 1453 MB (4.7x) | 764 MB (2.5x) |
| stem max grad B100 | 306 / 306 | 2472 (8.1x) | 2342 (7.7x) |
| stem avg grad B24 | 74 / 74 | 1439 (19.6x) | 612 (8.3x) |
| VGG avg fwd B60 | 735 / 184 | 1509 (2.1x) | 774 (1.1x) |
| VGG max grad B60 | 735 / 735 | 3181 (4.3x) | 2476 (3.4x) |
| stem max fwd B256 | 784 / 196 | declined | 1609 (2.1x) |
| stem max grad B256 | 784 / 784 | declined | 5645 (7.2x) |
| stem avg grad B128 | 392 / 392 | declined | 2296 (5.9x); eager 2288 |
| stem max grad B128, eager (METALJAX_COMPILE=0) | 392 / 392 | declined | 4852 (12.4x) |
| VGG max fwd B128 | 1568 / 392 | declined | 1399 (0.9x) |
| VGG avg grad B64 | 784 / 784 | declined | 3556 (4.5x) |
| VGG max grad B96 | 1176 / 1176 | declined | 3828 (3.3x) |
| global 7x7 avg B4096 | 1568 / 32 | declined | 319 (0.2x) |

(x = growth / max(in, out).)  Below the cap FIX is never above BEFORE.  The
max-pool gradient's remaining multiple is the scatter half of
select_and_scatter (int64 flat positions per output, an operand-sized base,
the reshape/slice copies), which this change did not touch.  With
METALJAX_MEM_BUDGET_MB=2500 the stem max-pool gradient at B256 (7.3 GB)
fails with RESOURCE_EXHAUSTED both compiled and eager (`logs/mem/oom-*.log`).

### Cost accounting

`WindowOpDecision` is shared by the lowering (entry `trace_cost`) and
`BlockCost`: a monoid fold charges 2 tape ops per offset (sequential) or
per window-dimension element (separable; a doubling dimension 2 x its
doubling steps); select_and_scatter's select 4 per offset sequential / 6
per window-dimension element separable; select_and_gather_add's 5 either
way; a slabbed arm 3 per slab plus the body once per slab (and it is
impure besides).  A cumulative scan and a one-element window are charged
nothing past the op and its body -- the 0.12.0 candidates' cost.  A 7x7
monoid fold is 98 units, a 31x31 separable one 124, a 3x3 max-pool JVP 45.
The walk charges the compiled fold's units even where the executor takes
the eager one-piece path (design item 6), whose tape cost is BEFORE's: op
by op a small pool is over-charged, so an eager loop around it flushes a
little more often than it needs to (conservative; no measurable effect in
review 3's eager rows).
These charges MOVE LOOP DECISIONS: the extra fold cost (+18 for a 3x3 pool
over BEFORE's, +45 for a 3x3 JVP, +63 for both in one body) can carry a
loop body across the unroll line (64 x cost <= 20000) or the 1500 chunk
line.  Review 2's `flip.py` (a 64-trip fori_loop with a 3x3 max pool plus K
elementwise steps): at K = 58 and 60 BEFORE unrolls the loop into main's
trace (cost 296 / 306, compiled_calls=1) and FIX does not (314 / 324, a
chunked body, compiled_calls=4); there the flip happened to help, 4.56 ->
3.76 ms (one process, not paired; `review2-regression/logs/flipcal2-*.log`).
`BlockBytes` is unchanged (it never charged the materialization; the
slabbed arm is eager, and the folds are O(operand)).

## Cost (paired, interleaved, fresh process per cell, 3 reps)

Round 0's table (the last one in this section): arms BEFORE =
`frozen-j012-merge12-0a7110e4` (main fdc702f), FIX = fix1 =
`frozen-j012-pool-fix1-ca383326` (round 0's code; fix2 is bit-identical on
the bits probe; rounds 1-2 changed the code since).  `probes/cases.py` defines the cases
(`name:mode:dtype:B<batch>`; default batches: stem B32, VGG B16, global 7x7
B64, 1-D (B,4096,128), 3-D (4,32,64,64,16) / (4,16,32,32,16), small
(8,16,16,8), 31x31 on (4,64,64,8)); grad = `jax.grad(sum(pool(x)**2))`.
`logs/final.jsonl`, `logs/cost-table-final.txt`.  No row is reliably
slower than BEFORE (worst median 0.96, stem avg bf16 fwd) -- but see
`glob7_max:grad` below, which is bimodal; the max-pool gradients, which
BEFORE ran through an argmax over the materialized windows, are 12-30x
faster.

Round 2 (`logs/r2/perf.jsonl`, `logs/r2/perf-eager.jsonl`,
`logs/r2/perf-tables.md`, `tools/r2/perf_rep.sh`; arms BEFORE, fix3 =
round 1, fix4 = round 2, whose compiled paths are identical to fix3's;
review 2's cases, `probes/r2/cases.py`; 3 reps, one lock hold per part,
order reversed on even reps).  Warm = median ms after 2 warm-up calls.
FIRST CALL (compile + first execute, `first_s`) is split by the state of
the OS Metal shader cache: "cold" is whichever of fix3 / fix4 ran first in
a rep (its fused kernels new to the cache), "warm" the other one, run
right after with the same kernels.

| case | BEFORE ms | fix3 ms | fix4 ms | fix4/BEFORE | first call: BEFORE s | FIX cold s | FIX warm s | cold/BEFORE |
|---|---|---|---|---|---|---|---|---|
| `stem_max:jvp` | 96.028 | 2.694 | 2.754 | 0.03 | 0.230 | 0.270 | 0.116 | 1.17 |
| `vgg_max:jvp` | 186.999 | 2.671 | 2.690 | 0.01 | 0.318 | 0.146 | 0.117 | 0.46 |
| `glob7_max:jvp` | 1.256 | 0.566 | 0.576 | 0.47 | 0.110 | 0.327 | 0.109 | 2.96 |
| `w7s1_max:jvp` | 47.293 | 1.389 | 1.392 | 0.03 | 0.191 | 0.114 | 0.114 | 0.61 |
| `stem_max:jvp:bf16` | 95.271 | 1.497 | 1.500 | 0.02 | 0.219 | 0.261 | 0.110 | 1.19 |
| `stem_max:fwd` | 2.628 | 1.518 | 1.509 | 0.57 | 0.125 | 0.207 | 0.108 | 1.65 |
| `stem_max:grad` | 97.904 | 6.827 | 7.435 | 0.08 | 0.329 | 0.320 | 0.135 | 0.90 |
| `stem_avg:grad:B16` | 4.939 | 2.142 | 2.269 | 0.46 | 0.219 | 0.288 | 0.124 | 1.32 |
| `vgg_avg:fwd` | 2.616 | 1.519 | 1.519 | 0.58 | 0.116 | 0.188 | 0.108 | 1.57 |
| `glob7_max:grad` | 1.643 | 0.982 | 0.992 | 0.59 | 0.213 | 0.670 | 0.117 | 2.91 |
| `w31_avg:fwd` | 2.393 | 0.401 | 0.381 | 0.16 | 0.123 | 0.351 | 0.106 | 2.86 |
| `small_avg:fwd` | 0.259 | 0.258 | 0.254 | 0.99 | 0.105 | 0.198 | 0.103 | 1.74 |
| `pool1d_avg:grad` | 3.944 | 2.200 | 2.201 | 0.58 | 0.211 | 0.199 | 0.118 | 0.94 |
| `cnn_step` | 11.509 | 4.343 | 4.341 | 0.38 | 0.368 | 0.492 | 0.064 | 1.34 |
| `cnn_step:bf16` | 10.759 | 3.666 | 3.653 | 0.34 | 0.538 | 0.664 | 0.062 | 1.23 |
| `cnn_jvp` | 9.101 | 0.482 | 1.118 | 0.12 | 0.215 | 0.340 | 0.113 | 1.58 |
| `hessvp` | 5.660 | 0.630 | 1.308 | 0.23 | 0.244 | 0.548 | 0.117 | 2.28 |
| `scan_pool` | 1.245 | 0.876 | 0.875 | 0.70 | 0.194 | 0.251 | 0.111 | 1.29 |
| `scan_pool_grad` | 9.519 | 4.560 | 4.276 | 0.45 | 0.840 | 0.943 | 0.175 | 1.12 |
| `scan_jvp` | 6.649 | 1.140 | 1.550 | 0.23 | 0.273 | 0.535 | 0.117 | 1.96 |
| `small_max:grad:bf16` | 0.536 | 0.322 | 0.323 | 0.60 | 0.149 | 0.333 | 0.112 | 2.12 |
| `small_avg:grad:bf16` | 0.346 | 0.270 | 0.270 | 0.79 | 0.105 | 0.263 | 0.104 | 2.50 |
| `small_max:jvp:bf16` | 0.429 | 0.247 | 0.246 | 0.59 | 0.113 | 0.191 | 0.100 | 1.66 |
| `vgg_avg:grad:bf16:B8` | 3.397 | 2.866 | 1.825 | 0.54 | 0.131 | 0.281 | 0.111 | 2.00 |
| `movavg100` | 1.203 | 0.450 | 0.457 | 0.38 | 0.107 | 0.121 | 0.100 | 1.13 |
| `cumlse` | 0.791 | 0.778 | 0.777 | 1.00 | 0.108 | 0.108 | 0.108 | 1.00 |
| `sas_wide` | 6.803 | 6.785 | 6.803 | 1.00 | 0.272 | 0.132 | 0.131 | 0.48 |
| `sas_wide_s1` | 43.276 | 42.751 | 42.740 | 0.99 | 0.287 | 0.176 | 0.176 | 0.61 |
| `cumsum_loop8` | 3.263 | 3.481 | 4.320 | 1.32 | 0.129 | 0.123 | 0.123 | 0.95 |
| `pool3d_max:jvp` | 16.569 | 0.704 | 1.084 | 0.07 | 0.134 | 0.247 | 0.104 | 1.86 |

**First call.**  Review 2 found FIX's first call 1.2-3x BEFORE's on most
compiled pooling programs.  That is real, but it is Metal SHADER
COMPILATION of the fold's larger fused kernels, not MLX tracing: a second
fresh process with the same kernels pays nothing extra (warm column:
0.10-0.18 s, at or below BEFORE's first call on every row), and
`tools/r2/firstcall_probe.sh` reproduces it directly
(`logs/r2/firstcall-probe.jsonl`: glob7_max:grad fix4 0.715 s, then fix4
0.114, fix3 0.145; BEFORE 0.208 then 0.122; w31_avg:fwd 0.356 -> 0.107;
glob7_max:jvp 0.321 -> 0.163, BEFORE 0.152).  So the cost is one-off per
kernel set while the OS cache keeps it: cold FIX first calls are up to
+0.2-0.55 s (2.9-3.0x on glob7 grad / JVP and the 31x31 sum, 1.2-2.5x on
most others; the VGG and 7x7 stride-1 JVPs, the stem max-pool gradient
and the wide select_and_scatter are FASTER cold than BEFORE, whose argmax
kernels were heavier).  A config sweep
that compiles many CNNs pays it once per distinct kernel set, not per
process.  Not reduced in round 2: shrinking the graphs (doubling for the
select's long dimensions, two offsets per combine) trades against the
warm times above; noted as a follow-up.

**Bimodal rows.**  Several FIX rows run in two modes with the SAME code
(fix3 and fix4 compile identical graphs, yet swap modes rep to rep):
cnn_jvp 0.47 / 1.13 ms, hessvp 0.53-0.63 / 1.28-1.32, scan_jvp 0.99-1.14
/ 1.55, pool3d_max:jvp 0.56 / 1.03-1.08, vgg_avg:grad:bf16:B8 1.8 / 2.9,
glob7_max:grad (round 1).  Every mode is well below BEFORE on all of them.
`cumsum_loop8` (no pooling at all: a 64-trip loop of 8 cumsums; identical
tape, cost, 1025 dispatches and compile decisions on every arm, review 2's
debug logs) measures 3.25-3.28 ms on BEFORE in every cell but 3.42-4.52 on
the FIX arms in the battery (median 1.32x for fix4, 1.07x for fix3); a
dedicated probe (`tools/r2/cumloop_probe.sh`, `logs/r2/cumloop-probe.jsonl`,
4 rounds of BEFORE fix4 fix4 BEFORE) gave 3.24-3.27 for both arms in rounds
2-4 and 4.36 / 4.53 for fix4 only in round 1.  6 of 17 FIX cells across
review 2 and round 2 hit the 4.32-4.52 ms mode, 0 of 14 BEFORE cells.
SETTLED in the closing round as NOT the arm: no slow cell in 22 + 11 + 10
randomized fresh-process cells of fix5, fix6 and fix4 (fix4 included).
The cause of round 2's slow cells is NOT explained: none of them was a
first load of its dylib file, so they are attributed to the session and
could not be reproduced (see "Closing round" below).

Op by op (METALJAX_COMPILE=0, 3 reps; fresh process per cell).  Review 2:
fix3 made small eager pools slower (small_avg:grad 1.18x, scan_pool 1.24x,
small_avg:fwd 1.15x: one slice + one combine kernel per window offset).
fix4 materializes small sequential monoid windows op by op (design item
6) and is at or below BEFORE on every eager row:

| case (METALJAX_COMPILE=0) | BEFORE ms | fix3 ms | fix4 ms | fix3/BEFORE | fix4/BEFORE | per-rep fix4/BEFORE |
|---|---|---|---|---|---|---|
| `small_max:fwd` | 0.252 | 0.245 | 0.254 | 0.97 | 1.00 | 1.00 / 1.00 / 1.01 |
| `small_avg:grad` | 0.370 | 0.436 | 0.373 | 1.18 | 1.01 | 1.01 / 1.01 / 1.01 |
| `small_max:grad` | 0.608 | 0.430 | 0.426 | 0.70 | 0.70 | 0.70 / 0.69 / 0.70 |
| `small_max:jvp` | 0.479 | 0.275 | 0.289 | 0.58 | 0.60 | 0.63 / 0.60 / 0.57 |
| `scan_pool` | 1.741 | 2.170 | 1.718 | 1.24 | 0.99 | 0.99 / 1.01 / 0.56 |
| `scan_pool_grad` | 20.103 | 14.521 | 12.761 | 0.72 | 0.63 | 0.63 / 0.64 / 0.62 |
| `cnn_step` | 11.775 | 4.735 | 4.760 | 0.40 | 0.40 | 0.40 / 0.40 / 0.40 |
| `stem_max:fwd` | 2.612 | 2.181 | 2.090 | 0.84 | 0.80 | 0.84 / 0.80 / 0.79 |
| `small_avg:fwd` | 0.275 | 0.315 | 0.262 | 1.15 | 0.97 | 0.97 / 0.87 / 1.00 |
| `pool1d_avg:grad` | 4.236 | 3.666 | 3.435 | 0.87 | 0.81 | 0.92 / 0.77 / 0.81 |

Round 1 (`logs/r1/perf.jsonl`, `logs/r1/perf-table.txt`; arms BEFORE,
fix1 = round 0, fix3 = round 1; same protocol, 3 reps, one lock hold per
rep).  The max-pool JVP (select_and_gather_add), now the gather fold, is
16-60x faster than BEFORE and round 0 (which kept BEFORE's argmax); the
rest re-measures round 0:

| case | BEFORE ms | fix1 ms | fix3 ms | fix3/BEFORE |
|---|---|---|---|---|
| `stem_max:jvp` | 105.306 | 103.333 | 3.203 | 0.026 |
| `vgg_max:jvp` | 190.645 | 186.434 | 3.010 | 0.016 |
| `glob7_max:jvp` | 1.213 | 1.226 | 0.726 | 0.61 |
| `w7s1_max:jvp` (separable) | 47.618 | 54.149 | 2.140 | 0.045 |
| `small_max:jvp` | 0.438 | 0.437 | 0.229 | 0.51 |
| `pool1d_max:jvp` | 84.266 | 85.712 | 2.146 | 0.026 |
| `w31_max:jvp` (separable) | 14.171 | 13.211 | 1.608 | 0.11 |
| `stem_max:jvp:bf16` | 95.589 | 95.559 | 1.527 | 0.016 |
| `stem_max:fwd` | 2.732 | 1.788 | 1.763 | 0.63 |
| `stem_max:grad` | 97.530 | 6.488 | 7.530 | 0.077 |
| `stem_avg:grad:B16` | 4.927 | 2.834 | 2.818 | 0.58 |
| `vgg_avg:fwd` | 3.921 | 1.657 | 1.682 | 0.43 |
| `glob7_max:grad` (9 reps) | 1.635 | 1.715 | 1.556 | 0.79 (0.53-1.08) |
| `w31_avg:fwd` | 2.378 | 0.374 | 0.378 | 0.16 |
| `small_avg:fwd` | 0.261 | 0.212 | 0.231 | 0.89 |
| `pool1d_avg:grad` | 3.850 | 2.605 | 2.621 | 0.68 |

`glob7_max:grad` (the global 7x7 max-pool gradient, the separable select)
is BIMODAL on FIX: a fast mode ~0.95-1.05 ms and a slow one ~1.55-1.75 ms,
against BEFORE's ~1.57-2.2 ms.  Over 9 paired reps here the FIX/BEFORE
ratio ran 0.53-1.08 (median 0.79); review 1 measured 0.62-1.25 over 9
(`review1-regression/logs/glob7-table.txt`).  Round 0's 0.59 below is the
fast mode, not a robust ratio: call it 0.5-1.25, i.e. at worst a 25 %
loss on a ~1.6 ms row in some sessions.  The bits probe (84 pooling
outputs) is bit-identical fix1 -> fix3 (`logs/r1/bits-fix3.npz`).

| case | BEFORE ms | FIX ms | FIX/BEFORE |
|---|---|---|---|
| `stem_max:fwd` | 2.632 | 2.349 | 0.89 |
| `stem_max:grad` | 97.881 | 7.414 | 0.08 |
| `stem_avg:fwd` | 2.640 | 1.730 | 0.66 |
| `stem_avg:grad:B16` | 4.908 | 2.110 | 0.43 |
| `vgg_max:fwd` | 2.448 | 1.501 | 0.61 |
| `vgg_max:grad` | 191.911 | 8.359 | 0.04 |
| `vgg_avg:fwd` | 2.489 | 1.508 | 0.61 |
| `vgg_avg:grad:B8` | 6.010 | 4.940 | 0.82 |
| `glob7_avg:fwd` | 0.525 | 0.390 | 0.75 |
| `glob7_avg:grad:B32` | 3.707 | 1.178 | 0.32 |
| `glob7_max:fwd` | 0.461 | 0.386 | 0.86 |
| `glob7_max:grad` | 1.648 | 0.972 | 0.59 (bimodal: 0.5-1.25) |
| `pool1d_max:fwd` | 2.003 | 1.297 | 0.65 |
| `pool1d_max:grad` | 83.143 | 3.275 | 0.04 |
| `pool1d_avg:fwd` | 0.971 | 0.739 | 0.75 |
| `pool1d_avg:grad` | 3.833 | 2.193 | 0.57 |
| `pool3d_max:fwd` | 0.563 | 0.433 | 0.79 |
| `pool3d_max:grad` | 16.979 | 1.276 | 0.08 |
| `pool3d_avg:fwd` | 1.131 | 0.565 | 0.48 |
| `pool3d_avg:grad` | 1.855 | 0.634 | 0.34 |
| `small_max:fwd` | 0.256 | 0.232 | 0.88 |
| `small_max:grad` | 0.517 | 0.306 | 0.59 |
| `small_avg:fwd` | 0.284 | 0.253 | 0.88 |
| `small_avg:grad` | 0.357 | 0.277 | 0.78 |
| `w31_avg:fwd` | 2.386 | 0.415 | 0.17 |
| `w31_avg:grad` | 4.521 | 0.542 | 0.12 |
| `w31_max:fwd` | 2.382 | 0.387 | 0.16 |
| `w31_max:grad` | 13.772 | 1.084 | 0.08 |
| `stem_max:fwd:bf16` | 1.854 | 0.774 | 0.42 |
| `stem_max:grad:bf16` | 96.237 | 4.375 | 0.05 |
| `stem_avg:fwd:bf16` | 1.868 | 1.776 | 0.96 |
| `stem_avg:grad:bf16:B16` | 3.447 | 1.324 | 0.37 |
| `vgg_max:fwd:bf16` | 1.406 | 1.273 | 0.90 |
| `vgg_max:grad:bf16` | 191.030 | 5.963 | 0.03 |
| `vgg_avg:fwd:bf16` | 1.422 | 0.829 | 0.59 |
| `vgg_avg:grad:bf16:B8` | 3.399 | 1.849 | 0.54 |
| `w7s1_max:grad` | 46.677 | 2.397 | 0.05 |
| `w5s1_max:grad` | 10.803 | 0.537 | 0.05 |
| `w4s4_max:grad` | 11.640 | 1.884 | 0.16 |
| `glob7_max:grad:B8` | 0.897 | 0.651 | 0.73 |
| `glob7_max:grad:B512` | 14.068 | 8.468 | 0.61 |

Past the old cap, FIX against XLA:CPU on this machine (`logs/above.jsonl`):

| case (past the old cap) | XLA:CPU ms | FIX ms | FIX/CPU |
|---|---|---|---|
| `stem_max:B128` | 9.124 | 6.164 | 0.67 |
| `stem_max:grad:B128` | 119.075 | 24.066 | 0.20 |
| `stem_avg:B128` | 9.950 | 6.131 | 0.61 |
| `stem_avg:grad:B32` | 8.701 | 5.001 | 0.57 |
| `vgg_max:B64` | 3.740 | 6.941 | 1.86 |
| `vgg_max:grad:B64` | 217.365 | 29.849 | 0.14 |
| `vgg_avg:B64` | 3.278 | 6.429 | 1.96 |
| `vgg_avg:grad:B32` | 13.570 | 13.646 | 1.00 |
| `glob7_avg:B2048` | 3.355 | 2.336 | 0.69 |
| `glob7_avg:grad:B64` | 0.325 | 2.406 | 7.82 |
| `stem_max:grad:bf16:B128` | 166.367 | 18.382 | 0.11 |
| `vgg_avg:grad:bf16:B32` | 32.069 | 7.891 | 0.25 |

Two rows lose to CPU: the VGG 2x2/2 forward (1.9x: the four stride-2 slices
read 0.8 GB at ~120 GB/s; CPU reads it at ~230 GB/s) and the global-7x7
average-pool gradient (7.8x: XLA:CPU's simplifier folds the transpose's
pad-of-a-broadcast cotangent; FIX sums 49 slices of a mostly-zero padded
array).  Both computed nothing at these sizes before.  Earlier arms:
`logs/cost-table-dev2.txt` (fold vs the materializing arm with the fold off
-- the old arm plus slabbing: BEFORE's code below the budget, measured at
0.94-1.53x of BEFORE, the outliers rows whose BEFORE cells are bimodal
too, e.g. pool1d_max fwd 1.9 / 3.1 ms -- against which the fold wins
everywhere it applies) and `logs/selcost-table.txt`
(the select fold's sequential/separable crossover).

## Deferred differences (Oleg's minor-bug rule; after 0.12.0)

* Zero signs of float max / min pooling (design item 6): a compiled and an
  op-by-op run can return different zeros where a window holds both -0 and
  +0; the compiled fold differs from BEFORE on some such outputs; about half
  match XLA:CPU on every arm -- the same rate, not the same outputs.  No fix
  (standing decision); pinned by `test_eager_one_piece_signed_zeros`.
* The max-pool select's NaN cases (design item 3): the separable selects and
  the JVP's NaN-followed-by-holes window -- closer to XLA:CPU than BEFORE,
  not exact; three strict xfails.  The materializing select arms (a window
  dimension past 64, or the folds off) keep "a NaN never wins" (last
  section); six more strict xfails.
* f8 / f4 window sums (up to 64 elements: the sequential fold, identical
  to BEFORE's results in review 3's `sem4.py`) and 16-bit sums of 31x31
  windows (separable, so not BEFORE's bits) differ from XLA:CPU's rounding
  -- some past the test tolerance -- on BEFORE and FIX alike (31x31 f16:
  6.5 % / 6.3 % of outputs bit-equal to CPU, max rel 7.9e-3 / 7.4e-3,
  reviews 1-2's `sem2.py`).

## Closing round (rebased onto main 27a8ea6)

The staged change was rebased from fdc702f onto main 27a8ea6 (the complex
tan / tanh kernel and the host LU); the one conflict in metal_lowering.cc
kept `ProveComplexTanh` and dropped the old `kWindowMax`.  The rebased tree
built unchanged (arm fix5); the final arm fix6 differs from it only in
comments.  BEFORE for this round is `frozen-j012-merge14-c158dd84` (main
27a8ea6).  Logs: `closing/logs/`, tools `closing/tools/`.

* Claims corrected (review 3): the zero sign of max / min between the
  eager one-piece path and the compiled fold (design item 6, the deferral
  list, `test_eager_one_piece_signed_zeros`: on fix5 26 of its 28 cases
  differ in some zero sign, e.g. 72 of 150 outputs on 3x3/2 SAME f32 max,
  all equal by value to each other and to XLA:CPU; on BEFORE the strict
  xfail XPASSes, its two runs agree); NaN exactness of the two selects
  (select_and_scatter exact with padding, select_and_gather_add only
  without holes) in the test comment and the lowering's
  METALJAX_WINDOW_SELECT_SEQ_MAX comment; 16-bit products in the summation
  order; the cost walk's charge for the eager one-piece path; a comment
  for a crop past the whole axis; the bitwise test's positive control.
* Spot perf, BEFORE vs fix5, 2 paired reps (`logs/spot-perf.jsonl`):
  stem_max:fwd 0.76, stem_max:grad 0.07, stem_avg:grad:B16 0.57, cnn_step
  0.38, small_avg:fwd 0.80, small_avg:grad eager 1.02 (round 2: 0.57 /
  0.08 / 0.46 / 0.38 / 0.99 / 1.01).  The fwd / avg-grad rows are bimodal
  on the old-base arm too: 4 reps of BEFORE / fix4 / fix5
  (`logs/spot3.jsonl`) give stem_max:fwd fix4 1.54-2.57 ms, fix5
  1.51-2.44, BEFORE 2.61-2.97; stem_avg:grad:B16 fix4 2.10-3.52, fix5
  2.09-2.78, BEFORE 4.88-5.01.  The rebase kept the picture.
* `cumsum_loop8` -- NOT the arm.  A randomized paired probe (seed
  20261112, 22 pairs, BEFORE / fix5 / a fresh byte-identical copy of
  BEFORE, fresh process per cell, `logs/cumloop-paired.jsonl`): median
  3.248 ms on all three, 0 slow cells (median > 4 ms) of 22 on each (Fisher
  exact p = 1.0); fix5 / BEFORE per pair 0.94-1.04, fix5 slower in 11 of
  22.  The verifier's own randomized run (`closing/verify1/v-cum.jsonl`)
  found 0 slow cells in 11 of fix6, 10 of fix4 and 11 of BEFORE (median of
  50 calls 3.215-3.265 ms on fix6 and fix4).  So the slow mode does not
  follow the code, fix4's included.
  Its CAUSE is unexplained.  None of round 2's five attributable slow
  cells (battery: fix3 rep 1 4.52, fix4 rep 2 4.32, fix4 rep 3 4.33 ms,
  `pool/logs/r2/perf.jsonl` lines 86 / 136 / 267; the dedicated probe's two
  round-1 fix4 cells) was a first load of its dylib file: each came after
  dozens of earlier loads of the same file.  They are attributed to the
  session (anything taking CPU from a dispatch-bound loop at ~3 us per
  dispatch; the sampler shows desktop apps at up to 120 % CPU) and could
  not be reproduced.
  A SEPARATE effect seen in the closing round: the first load of a NEW
  dylib file (fix5 and a byte-identical copy of BEFORE alike) takes
  0.51-0.74 s instead of 0.009 s in `jax.devices()`, and for about a
  second syspolicyd and XprotectService run at up to 18-54 % CPU
  (`logs/newfile-top-*.log`).  A 50-call bench on that first load is
  slowed: median 3.42 / 3.47 / 3.69 / 3.78 ms (0.2-0.5 ms above the
  3.25 ms of a second load), and one cell in five, 4.67 ms, reached the
  slow mode (`logs/newfile-r2bench.jsonl`, `closing/verify1/v-cum.jsonl`
  ctl rows).  200-call probes see a raised p90 and sometimes a median
  raised by ~0.15-0.2 ms, and cells of OTHER files run during the scan can
  be slowed too (`logs/cumloop-paired.jsonl` pair 1: fix5 3.41, the copy
  3.44, BEFORE 3.47 ms; verify1's ctl BEFORE 3.48).  A file not loaded for
  hours is not scanned again (0.036 s load, `logs/stale-probe.jsonl`).
  Advice either way: load a newly frozen arm once (a warm-up process)
  before timing it.

## What still declines

* select_and_scatter with negative padding (jax never emits it);
* a window dimension < 1 (malformed; the spec forbids it);
* nothing for size.

A materializing slab is bounded by max(64 MiB, one index of the largest
output dimension): a single huge window per output (e.g. a 1-D window over
10^8 elements with a GENERIC body) is not split further.  No monoid or jax
pooling select reaches the materializing arm at all past a window
dimension of 64 for the selects, never for the monoids.

## On the v0.32.4 MLX: the materializing selects keep "a NaN never wins" (2026-11-22)

Found while porting this change onto the rebased MLX (the port stage on main
2213e9a; logs `~/.cache/metaljax-bench/logs/jax0120/revendor/`).  The folds
do not use an arg reduction, and their tests pass unchanged on the new MLX
(maximum / minimum, the max / min / sum / prod reductions, where, the
comparisons, strided slices and offset `as_strided` views kept their
semantics from v0.32.0 to v0.32.4: only `thread` qualifiers and `cast_to`
casts changed in those kernels; `test_eager_one_piece_is_the_fold_bitwise`
and the strict xfails hold as they were).

The MATERIALIZING arms of the two selects (fold 0: a select with a window
dimension past 64, or every fold turned off) are an argmax / argmin over the
window copy.  Through MLX v0.32.2 a NaN never won those; v0.32.3 (#4291)
made the first NaN win.  The arms keep the old rule (`ops_reduce.cc`
`select_keys`, `select_arg`): the window copy is written with every NaN
replaced by the select's losing extreme (-inf for a maximum, +inf for a
minimum) -- the replacement is the copy itself, read from the strided view
-- and the plain argmax runs on it.  So:

* select_and_scatter (the max-pool gradient) is the v0.32.0 build's, bit for
  bit, NaN data included: the probe below, 64 VJP cases on each of three knob
  sets (default; `METALJAX_WINDOW_FOLD_MAX=0`; the same in 64-byte slabs),
  0 cells differ from BEFORE.  A window holding nothing above the losing
  extreme (only NaN and -inf for a maximum) selects its first element.
  Pinned against a numpy model of the rule
  (`test_wide_window_scatter_on_nan_data_is_the_first_max`,
  `test_forced_scatter_on_nan_data_is_the_first_max`; both fail on the
  closed form below).
* select_and_gather_add (the max-pool JVP) picks the same element and keeps
  the port's two ORDERED-data fixes: holes hold `select_loser` (as in the
  fold) and the inits compete, keeping the selection where GE / LE holds
  against the winner's RAW key (they come first in XLA's loop): an all -inf
  window of a max pool returns the inits' pair, as on XLA:CPU, where BEFORE
  returned the window's first element (my probe, folds off: 852 of 51972
  ordered-data tangents differ from BEFORE, each one where BEFORE differed
  from XLA:CPU and the arm equals it; `..._ordered_data_are_xla_exact
  [ordered]` and `test_wide_window_maxpool_jvp_is_xla_exact` fail on
  BEFORE).  A picked NaN keeps the selection (GE / LE against a NaN is
  false): BEFORE's pair, and XLA:CPU's where that NaN is the window's only
  data element in its first position, padding after it.  The raw key costs
  one output-sized read: the pick can be a NaN only when the NaN-mapped
  winner is the losing extreme, every mapped key then ties and the argmax
  returns position 0, so the raw key is the window's first position
  (`window_first`).  On NaN data the arm differs from BEFORE only on windows
  holding nothing but NaN, -inf and holes whose first position is a real
  -inf: the inits' pair here, that -inf's pair on BEFORE, and on XLA:CPU the
  window's LAST data element's (the NaN takes the selection and every element
  after it takes it back) -- so BEFORE equals XLA:CPU there wherever the
  first and last data elements carry the same tangent, and the arm does not:
  a REGRESSION from BEFORE under a constant tangent (`jvp` with
  `ones_like(x)`), on every window of this class that holds a NaN (an all
  -inf window without one is the ordered-data fix above: the inits' pair,
  as on XLA:CPU).  The released 0.11.9 plugin returns 1 there as well
  (`jax0120/alpha/ones-0119.log`).  The two-element case:
  x = [-inf, NaN], window 2 with the folds off (or a 65-wide window under
  the default knobs holding a real -inf and then NaN), tangent all ones:
  the arm returns 0; BEFORE, the closed form, XLA:CPU and this build's own
  fold return 1 (`select/review2/logs/ones.log`).  It stays inside the NaN
  deferral: telling such a window from an all -inf one takes a pass over
  the window (the any-NaN the closed form paid for).  Measured, every
  NaN-data tangent that differs from BEFORE, split (fixed: BEFORE differed
  from XLA:CPU and the arm equals it / both differ / regressed): my probe,
  folds off, 287 of 17324 (17 / 270 / 0); the review's probe
  (`select/review1/tools/rprobe.py`), folds off 940 of 50280 (871 / 69 / 0,
  the same in slabs), 65-130-wide windows under the DEFAULT knobs 111 of
  51840 (0 / 111 / 0); `select/logs/cmp3-s3.txt`, `rvana-s3.txt`.  The
  final review's probe (`select/review2/tools/sprobe.py`, random tangents,
  f32 / f16 / bf16; `review2/logs/classify.txt`): 183 / 3,253 / 3 on small
  windows forced onto the arm, 36 / 1,554 / 1 on 65-130-wide ones under the
  default knobs -- the 4 regressed cells are bf16 tangents that rounding
  made equal between the first and last data elements.  Pinned
  by `test_wide_window_gather_on_nan_data_is_the_first_max` and
  `test_forced_gather_on_nan_data_is_the_first_max` (a numpy model of the
  rule, plus XLA:CPU on the one-element NaN windows), which fail on BEFORE
  (the -inf windows), on the closed form, and on the round-1 form of this
  arm, which compared the inits against the NaN-MAPPED key and so handed a
  picked NaN to the inits -- a regression from BEFORE that a review caught
  (`[1, 2, NaN]`, window 65, padding (0, 64): BEFORE and XLA:CPU give the
  third window the NaN's tangent, that form 0; `select/review1/`).
* On data without NaN both arms equal the default-knob folds cell for cell
  (forced and slabbed, every probe case: ties, -inf, signed zeros, SAME /
  VALID / explicit padding, base and window dilation, max and min; the 65-
  and 66-wide windows against `METALJAX_WINDOW_FOLD_MAX=256`'s folds), and
  so XLA:CPU wherever the folds do.  Where they do not: on some padded
  shapes XLA:CPU's JVP does not return the first of tied maxima
  (3x3/2 SAME over 2x15x16x4: 37-66 of 512 tangents per data kind; a 66x2
  window with explicit padding: 144-203 of 580), on every arm and BEFORE
  alike -- found here, not investigated beyond one lead: on a 65x2 window
  XLA:CPU returned the first tie in column-major window order (the size-2
  axis outer) in every cell the final review inspected, where the plugin
  and its folds go row-major (`select/review2/tools/tiecells.py`; 2,888
  differing tangents in `review2/logs/sana.txt`, the same on every arm).

NaN-in-window exactness of the selects is DEFERRED past 0.12.0, as for the
folds (which are not XLA-exact past 9 window elements either): on a window
holding a NaN, XLA's loop lets the NaN take the selection and the element
after it take it back.  Six strict xfails pin the arms' difference
(`test_materializing_selects_nan_in_window[vjp_nan_SAME|vjp_nan_VALID|
jvp_nan]`, folds off; `test_wide_window_maxpool_vjp_nan[SAME|VALID]`,
`test_wide_window_maxpool_jvp_nan`, default knobs), each raising only the
comparison's AssertionError.

The probe: `select/tools/probe_sel.py` (152 cases, every output of Metal and
XLA:CPU saved bit for bit), `cmp_sel.py`, `ana1.py`; results
`select/logs/probe-summary-s1.txt`, `ana1-s1.txt`, `ana-fold256.txt`
(under `~/.cache/metaljax-bench/logs/jax0120/`), run on arm s1; arm s2
reproduces every output bit for bit (`probe-s2-vs-s1.txt`), and the final
arm s3 differs from s2 only in the gather arm's NaN-data tangents with the
folds off (14 of 240 outputs per forced knob set, none under the default
knobs; `probe-s3-vs-s2.txt`), compared three ways in `cmp3-s3.txt`.

Tried and withdrawn: for one port round (arm R7, 2026-11-21) `select_arg`
computed XLA's loop in closed form (the first maximum after the window's
last NaN, plus the gather arm's any-NaN), exact on NaN data but costly on
these arms under the default knobs -- JVP up to 2x, gradient up to 1.45x
in one piece and 1.53x in slabs (that cell forced into slabs with
`METALJAX_WINDOW_ONE_PIECE_MAX=0`), peak footprint 2.4-3.2x on the
one-piece path
(`revendor/review1-regression/perf/wide-table.txt`,
`revendor/review2-regression/perf/selmem-table.txt`).  A small generated
kernel running XLA's loop per window would be the cheap exact form, if
NaN-in-window exactness is ever wanted.

Cost now, against BEFORE (merge16, the v0.32.0 build) and against the closed
form (merge17), 7 paired reps, each arm warmed by its own discarded process,
order randomized, medians of the per-rep ratios to BEFORE
(`select/perf/perf-s3.jsonl`, `table-s3.txt`; arm
`frozen-j012-select-s3-2efd079f`):

| cell | now | closed form |
|---|---:|---:|
| global 112x112 max pool over 8x112x112x64: JVP / gradient | 1.19x / 1.07x | 1.64x / 1.28x |
| 1-D window 128 stride 64 over 32x4096x128: JVP / gradient | 1.05x / 1.025x | 1.65x / 1.35x |
| 65-wide stride 1 over 8x4096x64, one piece: JVP / gradient | 1.06x / 1.04x | 1.47x / 1.43x |
| the same in slabs: JVP / gradient | 1.11x / 1.08x | 1.55x / 1.52x |
| folds off (`METALJAX_WINDOW_FOLD_MAX=0`): stem_max JVP / gradient | 1.04x / 1.03x | 1.055x / 1.04x |
| folds off: glob7_max JVP / gradient | 1.15x / 1.17x, or 1.42x in a slow mode (below) | 1.45x / 1.27x |
| folds (control): stem_max gradient, cnn_step | 1.004x / 0.997x | 1.004x / 0.997x |

Peak footprint growth (the 65-wide cells): one piece 592 / 1048 MB for the
gradient / JVP against BEFORE's 592 / 1040 (closed form 1888 / 2474), in
slabs 175-191 (bimodal over the reps, as on s2) / 22 against 223 / 54.
The gather arm's raw-key read (`window_first`, output-sized) came with s3;
s2's own battery put the JVP cells between 0.003 above and 0.03 below
s3's (gmax112 1.16x, slabs 1.09x, glob7 1.16x; `table-s2.txt`), not paired
against s3, so that difference is not resolved from noise.

The glob7_max gradient with the folds off is BIMODAL per process on this
arm: about 1.82 ms or about 2.23 ms, 1.17x or 1.42x of BEFORE's 1.56 -- and
the slow mode is slower than the closed form (1.98-2.04 ms in every
process).  The battery above drew the fast mode in all 7 timed processes
(two of its warm-up processes show the slow one, 2.24 ms); the final
review's battery (`select/review2/perf/table-r2.txt`, `perf-r2.jsonl`, the
same protocol) drew the slow mode in 4 of 7 (2 fast, and one at 1.92 ms
in the rep where BEFORE read 1.94, the 0.99 of the range) and reads 1.42x
[0.99-1.43].  BEFORE shows a slow process in 2 of 28 (1.94 and 1.96 ms)
and the closed form in none, so the mode belongs to this arm; unexplained.  Every other
materializing cell except the global 112x112 ones reproduced within noise in the review's battery (w128
1.05x / 1.02x, 65-wide one piece 1.06x / 1.04x, slabs 1.11x / 1.085x,
stem_max 1.04x / 1.035x, glob7 JVP 1.16x).  The global 112x112 cells swing
per process: the gradient is bimodal on every arm, BEFORE included (about
1.4-2.0 ms or 2.1-2.8 ms), and so is BEFORE's JVP (0.53-0.65 or 0.83-1.00
ms; most of its slow processes fell in the review's battery): the review
read 0.72x / 0.74x where the battery above read 1.19x / 1.07x, so their medians over 7
reps are not reliable either way.

What is left is the NaN replacement: the window copy is written by an
isnan-and-select over the strided view instead of MLX's copy kernel (op by
op, the isnan mask first, an extra window-sized write).  The cost is largest
where the select is most of the program (glob7, one output per window:
1.15-1.17x, the gradient's slow mode 1.42x); why the fused select over the
strided view runs slower than
the copy kernel was not isolated.  Mapping the NaNs on the operand instead,
before the window copy, measured no better (1.04-1.25x, w128 JVP 1.13x;
`select/perf/table-x3.txt`).  With every fold off the forward max pool of
a gradient materializes too, and its plain window copy is no longer the
same array as the select's NaN-mapped one: a 65-wide gradient grows 2.05x
the copy against BEFORE's 1.05x (`select/logs/mem-fold0-*.log`, measured
on s2, whose gradient path s3 keeps; default knobs fold the forward and are
unaffected).
