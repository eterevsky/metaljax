# Row 10 (DeepSeek-V2-Lite / maxtext): the ragged_dot cliff, diagnosed and fixed

**2026-08-28.  Post-0.11.6 optimization campaign, row 1 of N.**
Baseline: 1948.2 ms/tok (0.11.6 gate cell) vs mlx-lm's 10.6 — a 184× gap.
Logs: `~/.cache/metaljax-bench/logs/row10-opt/`.

## Comparator provenance (the ᵖ in STATUS.md)

Re-ran mlx-lm (bench venv, mlx-lm 0.31.3 / mlx 0.32.0) on the original
`deepseek-ai/DeepSeek-V2-Lite-Chat` repo: **10.5 ms/tok decode**, 64 tokens,
greedy, `mx.get_active_memory()` = **31.4 GB** — the full bf16 model
resident, no quantization.  The 10.6ᵖ cell is a legitimate bf16 comparison;
our maxtext row also computes in bf16 (`weight_dtype=bfloat16`, activations
bf16, `preferred_element_type=self.dtype`).

## Diagnosis: where 1948 ms/token went

The instrumented rerun reproduced the cell (1958.7 ms/tok, identical decode
text).  One decoded token = one `jit__generate_jit` execute: 89 tape
entries, 9 compiled calls, 5 flushes of which 2 trimmed the pool — not a
dispatch-count pathology.  The engine's own bytes model priced the execute
at **297 GB of movement**, 237 GB of it in the 26-iteration MoE layer scan
(9.1 GB/layer/token).

Root cause: maxtext's only non-Pallas sparse path (`sparse_matmul=true`)
calls `jax.lax.ragged_dot`, and jax's lowering for every backend without a
native ragged_dot (i.e. everyone but TPU/GPU-Triton) is
`_ragged_dot_general_impl` — "ragged_to_dense": broadcast the rows to
`[g, m, k]`, mask by the `cumsum(group_sizes)` intervals, contract against
the full `[g, k, n]` expert stack over BOTH g and k.  maxtext additionally
pads the rows to the ragged tiling (512).  For decode (1 token × top-6 = 6
real rows) each of the 26 MoE layers therefore ran three
`[64, 512, 2048] × [64, 2048, 1408]` dense GEMMs — **~910× the FLOPs of the
6 rows × 6 live experts actually needed** — plus the mask materialization,
plus a transpose-materialized copy of the weights from the emitter's
contracting-pair order, plus a 370 MB `dynamic_slice` COPY per weight per
layer (the scan carries the stack `[26, 64, 2048, 1408]` as a transposed
view of the checkpoint layout; MLX's dynamic slice is a copy because the
offset is data).

Microbenchmark (real shapes, `microbench_ragged.py`): one ragged dot =
**20.75 ms**, of which the pure dense GEMM (cell D) is 18.2 ms — the row is
FLOP-bound on a 910×-inflated GEMM, not bandwidth-bound.  78 dots/token ×
20.75 ms = 1619 ms ≈ the row.  The active-experts floor (cell E) is
0.26 ms/dot.  Mask tree alone: 1.3 ms.  Pair-order transpose copy:
1.8 ms.  Slice copy: +1.3 ms.

## Fixes (all engine-side; no benchmark-code changes)

1. **Ragged-dot recognizer** (`metal/metal_ragged.cc`, opcode
   `metaljax.ragged_dot`, `runtime/emits.cc`): matches the exact
   ragged_to_dense fingerprint — pad → broadcast → iota/cumsum interval
   mask → select → dot_general contracting `[2,0]×[1,0]` — and emits ONE
   `mx::gather_mm(sorted_indices=true)` over the real (pre-pad) rows, the
   per-row group index recovered from the same cumsum
   (`eid_i = #(ends <= i)`, nondecreasing by construction).  Rows the dense
   mask zeroes everywhere (tiling pad, anything past `cumsum[-1]`) come
   back as the exact zero rows the dense form computes.  Two documented
   deviations, both "implements ragged_dot's contract rather than the
   fallback's accidents": non-finite weights in never-selected experts
   (dense: 0×NaN pollutes; gather: never read), and non-partition
   group_sizes (nothing a bincount produces).  Mixed-dtype dots
   (`preferred_element_type` ≠ input dtype) decline — the gather would
   round the output.  The walk follows `func.call` symbols (maxtext outlines
   scan bodies; the region-only walk the moe recognizer uses never sees
   inside them — which is also why AnalyzeMoe's candidate scan never met
   this dispatch).  `METALJAX_RAGGED=0` disables.

2. **Stacked-weights extension** (same file): proves `w` is
   `dynamic_index_in_dim(stack, layer)` out of a pass-through carry whose
   init is a `[1,0,2,3]` transpose of the contiguous `[g, L, k, n]`
   checkpoint argument, absorbs the helper call (the 3 × 370 MB/layer
   copies), and gathers matrix `group·L + layer` straight out of the
   original buffer — the emit's transpose-back + flatten is a zero-copy
   view, and `gather_mm`'s kernel takes the expert axis stride from the
   array (`batch_stride_b = b.strides()[-3]`), so no copy anywhere.
   Needed one splice accommodation: `Inline` unbinds a callee argument
   whose operand a recognizer absorbed (the call-aware use-count rule
   proved nothing reads it).

3. **Unit-axis reshape as a view** (`runtime/ops_shape.cc`): a reshape that
   only inserts/removes size-1 axes now lowers as `mx::squeeze` /
   `mx::expand_dims` — views — where `mx::reshape` copies any
   non-row-contiguous operand.  This is jax's `dynamic_index_in_dim`
   (dynamic_slice + reshape) over any transposed stack.

4. **Contracting-pair-order canonicalization**
   (`metal/metal_lowering.cc::LowerDotGeneral`): the contraction pairs of a
   multi-contract dot are jointly reordered so the BIGGER operand's
   contracting dims come out ascending — its canonical transpose is then a
   no-op instead of a whole-operand materialized copy (jax's ragged
   fallback lists `(k, g)` against `[g, k, n]` weights).  Output-invariant
   (batch pairs untouched).

## Results (row-10 protocol: budget 105, sys 110, rss 112, decode 8)

| cell | 0.11.6 baseline | fixes 1+3+4 | + fix 2 (stacked) |
|---|---|---|---|
| decode ms/tok | 1948.2 / 1958.7ᵣ | 306.5 | **113.9** (confirm 113.4) |
| prefill ms | 2028 / 1960ᵣ | 555 | 186.0 (confirm 185.1) |
| warmup s | 20.8 | 6.3 | 4.3 |
| peak footprint GB | 89 / 95ᵣ | 85 | 91 |
| per-token profile | 5 flushes, 2 trims | 5 flushes, 2 trims | 5 flushes, **0 trims** |
| decode text | " Paris.\n\nThe official language is" | identical | identical |

ᵣ = instrumented rerun of the baseline binary, same protocol.
**17.1× on the row cell**; measurement binary frozen as
`~/.cache/metaljax-bench/frozen-row10-ragged-3debbc33.dylib` (tree 7c54b41
+ this diff).  One load-phase mem_guard slope kill on the first stacked
attempt (projected 114 GB at +13 GB/sample during checkpoint restore — the
same ramp every baseline run had; clean kill, no panic, rerun completed).

No-regression evidence, all on the final build: execute_test all-pass (575
ok lines; incl. 10 new ragged / scanned-stack / reshape-view / pair-order
cases), ingest_test 0 failed, texmo_gate --limit 20: 20 ok / 0 decline /
0 fail, row 11 = 16.15 ms/tok (0.11.6 cell 16.35), row 14 = 31.40 (cell
31.85), token streams identical to their gate records.

## Remaining gap (113.9 vs mlx-lm 10.5, ~11×) — attribution

The pathology is gone; what remains is dispatch density, not a wrong path:

* ~16 ms/token is the maxtext-harness floor at ANY size (row 11's 0.6B
  dense model decodes at 16.15 ms through the identical machinery).
* Genuine streaming is now ~5 GB/token (6 live experts × 3 × 26 layers
  ≈ 2.7 GB, shared experts ≈ 0.9, attention ≈ 0.8, logits 0.4) ≈ 10-15 ms.
* The rest is per-kernel dispatch across ~26 layers × ~25-30 launches
  (MLA attention chain, the router's top-k/sort/scatter/cumsum bookkeeping,
  3 gather_mms, shared-expert FFN) plus 5 flush syncs — the same
  launch-bound decode class as the sub-ms texmo rows and the 0.11.0
  gemma decode finding.  mlx-lm's layer is ~9-10 launches with none of the
  router bookkeeping.  Closing it is a decode-loop launch-amortization
  campaign (deeper fusion / persistent decode kernels), not a row-10 fix.

Prefill (186 ms for 64 tokens ≈ 2.9 ms/token-in-batch) no longer resembles
the decode cost — consistent with the launch-bound reading.

## jax 0.12: the second spelling of the interval starts (2026-10-28)

jax 0.12 rewrote `ragged_to_dense`'s starts from `concatenate([0],
group_ends[:-1])` (0.11.2 lax.py) to `group_ends - gs` (0.12.0.1
lax.py:7299).  The recognizer knew only the first, so under jax 0.12 every
candidate was rejected ("the interval starts are not a shifted cumsum") and
every `lax.ragged_dot` MoE ran the dense masked GEMM again -- correct
answers, the 1948 ms/token class for row 10.  `MatchStarts` now accepts
both: `subtract(ends, gs)` is proven by `sub.lhs == ends` (the same value
the upper bound reads), `ends` being the inclusive cumsum `MatchCumsum`
recognizes, and `sub.rhs` being THAT cumsum's own counts; integer
arithmetic makes `ends[j] - gs[j] == ends[j-1]` exact, so the intervals
are the concatenate form's.  Only the subtract is absorbed (the base emit
reads `ends`).

That equivalence of the STARTS survives wraparound; the emit's group
index did not.  It read row i's group as `#(ends <= i)` over int32 bounds
and the true row index, which is the dense mask only for non-decreasing
ends that the int32 compare reads as the dense chain does -- and jax
builds the iota and the cumsum in group_sizes' dtype, which may be any
integer type, and lets the sizes be anything.  Two classes were silently
wrong (both predate 0.12 -- the concatenate spelling had the same
exposure in 0.11.x -- and the jax-0.12 fix made them live again):

* *Other dtypes.*  int8 [100, 100] over 200 rows (ends [100, -56], the
  dense iota wrapping with them) put rows 0..99 on expert 1; uint8/int16/
  uint16 likewise past their ranges, oversized int8 sizes at any row
  count; uint32 [10, 3e9] over 20 rows (reachable with x64 off: unsigned
  bounds past INT32_MAX, no wrap) and int64 [2^31, 5] under x64 went
  negative or truncated in the int32 cast.  MatchRoot now admits only
  signed 32-bit bounds and row iota and DECLINES the rest by name
  ("narrower than 32 bits", "unsigned", "wider than 32 bits") -- static,
  no run-time cost; the dense chain is the CPU's answer bit for bit;
  jax's bincount and maxtext are int32.
* *int32 cumsums that wrap or step down.*  [2^31 - 1, 5] put every row on
  group 1 (the dense chain: group 0), [5, 2^31 - 1] rows 0..4 on group 1
  (dense: group 0, then zero rows -- group 1's interval straddles the
  wrap and holds nothing), [5, -10, 3] every row on group 2.  The emit now
  counts against the cumsum's running maximum, `cummax(ends)` -- one
  [g]-element scan per base dispatch, nothing per row -- which picks each
  row's FIRST member group: the dense answer exactly for every row that
  lies in at most one interval (every partition, sizes past the rows, a
  single wrap, negative sizes that never re-cover rows).  For
  non-decreasing ends it is `ends` itself, so no existing answer moves.

What remains is a row in TWO OR MORE intervals: the dense chain sums the
groups, the gather takes the first.  It needs a later interval re-covering
rows -- a negative size and a climb back ([6, -4, 2]: rows 2, 3 in groups
0 and 2) or int32 sizes summing past 2^32 ([2^31 - 1, 2^31 - 1, 5]: rows
0..2) -- never a partition or a bincount, and no static test excludes it;
an exact answer would cost the dense GEMM or a host read of `ends` per
dispatch.  Documented as deviation 2 (metal_ragged.cc), pinned by
tests/test_ragged.py both as a strict xfail against the CPU and as the
exact first-member answer on exactly the double-covered rows; the
decision is Oleg's.  Also: with g = 1 jax's cumsum window carries no
padding attribute, which `MatchCumsum` -- now part of the 0.12 starts
proof -- read as a rejection; an absent padding is StableHLO's all-zero
default, which is exactly [g - 1, 0] for one group, so it matches again
(upstream lax/shape_poly/export `-k agged`: 9 rejections on jax 0.12, 8 of
them lax_test's, 0 on 0.11.2, before this).  The same default admits the
DECODE form at g = 1 (top-1 over one expert), now pinned too.

Pinned by fixtures of both spellings (`tests/data/ragged_decode_
{concat,subtract}_starts.mlir`, the same D1 program from jax 0.11.2 and
0.12.0.1), execute_test's "ragged spellings" group and
`tests/test_ragged.py` (incl. three non-cumsum mutants that must decline;
a build that accepted any subtract fails all three), and the match
DECISIONS on plain jitted `lax.ragged_dot` -- execute_test's "ragged plain
forms fire" and `test_ragged_match_decisions`: one ragged dispatch per
program (f32, bf16, f16, padded rows through an absorbed inline pad,
uncovered tail, scanned stack, g = 1, sizes past the rows, wrapped and
stepped-down int32 sizes), every non-int32 sizes dtype and mixed dtypes
declining by name, and the g = 1 decode layer firing in the decode form
(execute_test D10).  Values alone cannot pin this: a base form that
stops matching still computes the right answer.  On jax 0.12 the
execute_test ragged-decode dispatch drops match 0.11.2's in the decode arm
(d1 -> 151, d3 -> 38, ...); the base arm carries the envelope's cummax, one
small kernel per base dot or per shared `ends` in a compiled graph (d1 253
-> 256, d3 72 -> 73).  The decode-arm answers were bit-identical to
0.11.2's (measured before the envelope, which they never read); upstream
`-k agged` (lax/shape_poly/export) matches 40 candidates as on 0.11.2; the
tiny DeepSeek-V2 maxtext run fires 3 base ragged dispatches in prefill
(g8m128M512) and 3 decode per generate step: 476 -> 428 dispatches/token,
unchanged by the envelope (the decode form never reads `ends`), prefill
432/434 -> 434/436 -- identical on the 0.11.2 arm, same output text.  A
DeepSeek-V2-Lite-sized prefill dot ([512, 2048] x [64, 2048, 1408] bf16)
measured 1.786-1.794 ms before the envelope and 1.794-1.797 ms after
(interleaved, medians of 300; ~0.3 %, at the noise floor).  Row 10 itself
(DeepSeek-V2-Lite, the ~105 GB protocol) was not re-measured here; the
gate does that.  Logs: `~/.cache/metaljax-bench/logs/jax0120/ragged/`,
`.../ragged-fix/` and `.../ragged/round3/`.
