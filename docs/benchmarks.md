# Benchmarks

The texmo sweep's history is in [`benchmarks/texmo.md`](../benchmarks/texmo.md);
test counts and performance per release are in [`PROGRESS.md`](../PROGRESS.md).

## Real models

Twenty models through unmodified JAX code, all measured 2026-11-26 by the
release gate on this release's binary (`frozen-0120rc2-07ccf7b6`, jax
0.12.0.1, macOS 27.2.1, M5 Max with 128 GiB), one GPU process at a time
with a cool-down between rows. The 0.11.9 column is that release's gate
(2026-09-27/28, jax 0.11.2, the MaxText rows 10, 14, 15 and 19 on jax
0.11.0, macOS 26.6.2). Every cell was timed through `np.asarray`
(`jax.block_until_ready` is a no-op on this backend). **goal** is the best
non-metaljax cell for that row at the **same precision and workload** —
same checkpoint, prompt window, generated token count, batch, resolution
and encoder set; custom kernels are fair game, different quantization is
not. The goal cells come from earlier runs; this gate did not re-measure
them. Provenance, per-row protocols, memory footprints, jax-CPU cells and
every caveat live in [`STATUS.md`](../STATUS.md) and [`models.md`](../models.md).

Metric: LLM rows = warm decode ms/token; vision = forward ms; diffusion =
ms/diffusion-step; training = ms/step. Lower is better; ratio < 1 means
metaljax is ahead.

| # | model | metric | **metaljax 0.12.0** | 0.11.9 | goal (framework) | ratio |
|---|---|---|---:|---:|---:|---:|
| 1 | gemma4-31B bf16 | ms/tok | **126.3** | 123.2 | 111.2 llama.cpp | 1.14× |
| 2 | gemma4-12B bf16 | ms/tok | **57.9** | 58.1 | 44.2 llama.cpp | 1.31× |
| 3 | gemma4-26B-A4B bf16 (MoE) | ms/tok | **31.5** | 31.2 | 16.9 llama.cpp | 1.86× |
| 4 | gemma4-E2B bf16 | ms/tok | **16.9** | 16.9 | 10.5 mlx-lm | 1.61× |
| 5 | Qwen3-8B bf16 | ms/tok | **36.1** | 36.2 | 29.6 llama.cpp | 1.22× |
| 6 | Llama-3.1-8B bf16 | ms/tok | **34.5** | 39.2 | 29.2 llama.cpp | 1.18× |
| 7 | gpt-oss-20b (native MXFP4) | ms/tok | **13.0** | 13.2 | 8.8 mlx-lm | 1.48× |
| 8 | Qwen3.6-35B-A3B (MoE) | ms/tok | **21.2** ¹ | 23.5 | 13.7 mlx-lm | 1.55× |
| 9 | R1-Distill-32B bf16 | ms/tok | **204.0** | 198.3 | 114.9 llama.cpp | 1.78× |
| 10 | DeepSeek-V2-Lite (maxtext) | ms/tok | **42.3** ² | 20.3 | 10.5 mlx-lm | 4.03× |
| 11 | Qwen3-0.6B (keras-hub) | ms/tok | **5.1** | 5.1 | 3.2 mlx-lm | 1.59× |
| 12 | Mixtral 8×7B bf16 | ms/tok | **69.2** | 70.5 | 53.5 mlx-lm | 1.29× |
| 13 | gemma4-E2B keras-int4 | ms/tok | **5.8** | 6.0 | 4.5 mlx-lm 4-bit | 1.29× |
| 14 | Qwen3-0.6B qwix-int8 | ms/tok | **25.6** | 26.3 | — | — |
| 15 | Qwen3-8B qwix-int8 | ms/tok | **266.0** ¹ | 265.5 | — | — |
| 16 | SigLIP 2 (b1 forward) | ms | **36.8** | 41.7 | 29.8 torch-MPS | 1.23× |
| 17 | SD 3.5 Large @512² | ms/step | **454.4** | 457.2 | 553 torch-MPS | **0.82×** |
| 17 | SD 3.5 Large @1024² | ms/step | **2089** | 2103 | 3078 torch-MPS | **0.68×** |
| 18 | LoRA gemma4-E2B train | ms/step | **116.5** | 115.1 | 135.6 torch-MPS | **0.86×** |
| 19 | Qwen3-0.6B maxtext train | ms/step | **369.5** | 362.6 | 818 torch-MPS | **0.45×** |
| 21 | Qwen3.8-27B bf16 | ms/tok | **141.9** ¹ | 142.6 | 98.2 llama.cpp | 1.45× |

¹ The second run of the row in the gate. Its first run, the first with
the new plugin binary, read slower: row 8 24.6, row 15 347.0, row 21
154.4 ms/token (see [*Known costs in 0.12.0*](../CHANGELOG.md#0120)).
² The first of the row's two complete runs in the gate; the second read
40.8 ms/token. Unlike rows 8, 15 and 21, this row showed no slow first
run in the first release candidate's gate, so the first, less favourable
reading stands. This release decodes row 10 about 2× slower than 0.11.9
did; the cause and the coming fix are under [*Known costs in 0.12.0*](../CHANGELOG.md#0120).

Reading the table: metaljax is ahead of PyTorch-MPS on every training and
diffusion row, and behind the dedicated Metal inference stacks on decode —
mlx-lm runs on the same Metal library underneath, so that band is the
optimization target, and llama.cpp's hand-written kernels lead even
mlx-lm on bf16. Rows without a goal cell have no like-for-like
non-metaljax implementation (rows 14/15 are qwix-quantized JAX models).
Several rows do not run on the JAX CPU backend at all at these sizes;
where they do, the CPU cells (jax 0.12.0.1's, from the same gate) are in
`STATUS.md` (e.g. row 19: 2001 vs 369.5 ms/step, row 16: 341.1 vs 36.8 ms,
row 2: 313.8 (CPU in f32) vs 57.9 ms/token).
Row 20 (Qwen3-235B-A22B 3-bit, 45.2 ms/tok at 0.11.8) left the suite at
0.11.9: it needs ~104 GB of a 128 GB machine, more than a desktop session
leaves free (`STATUS.md` fn 21).

Correctness for these rows is gated the same night: greedy token streams
are compared against the jax-CPU backend, and every divergence is
accounted for (at the 0.12.0 gate: gemma4-E2B parts from CPU at token
51, as at 0.11.9's gate, where that divergence was certified benign as a
1-bf16-ULP logit tie of the accepted accumulation-order class; the other
five CPU-comparable rows agree exactly over 64 tokens).

## Training and recurrent workloads

The acceptance workload, texmo, is a 106-config language-model training suite
(dense, GRU/LSTM-family and linear-RNN cells, from tens of weights to
several million) plus a 223-config performance sweep. At the 0.12.0
release (jax 0.12.0.1; every release's and alpha's results are in
[`PROGRESS.md`](../PROGRESS.md)):
**106/106 correct** — one jitted training chunk per config executed on
both backends from identical inputs, every output leaf compared against
jax-CPU at a 1-ULP sensitivity-scaled tolerance — and the perf sweep is
**1.18× faster** than the standing anchor over 223 matched configs (141
configs improved >5 %, one regressed >5 %) and 1.03× faster than
0.11.9's release sweep.

How it gets there: pure programs and counted-loop (`scan`/`fori_loop`)
bodies are traced once into a fused Metal graph and replayed; small
statically-counted loops are unrolled into the enclosing trace, so a whole
recurrent-model training step (forward scan + backward + AdamW) becomes a
single graph replay. On top of that, recurrent scan bodies that
pattern-match as elementwise/matvec cells (rnn/gru/mgru/lrnn/rglru family
— forward *and* the AD-generated backward loop) compile to a single
generated persistent Metal kernel: the whole scan is one kernel launch,
with state in registers (small cells), register-block lanes (small block
matvecs, in-lane reductions and narrow rectangular readouts), or one
threadgroup per batch element with the feature dim as the thread axis
(full-width cells like `gru.256`, including rectangular fused-gate dots).
Very wide cells (`gru.1024`-class) deliberately stay on the compiled-graph
path, where batched matmul wins. Weight-gradient accumulations are handled
by loop fission: the kernel stacks per-step operands and the einsum runs
as one batched matmul after it.

## openxla/xla benchmark suite

The single-device benchmarks from
[xla/tools/benchmarks](https://github.com/openxla/xla/tree/main/xla/tools/benchmarks)
(HLO converted to StableHLO with `xla-translate`, run via
`scripts/run_stablehlo_bench.py`; ms per call, identical seeded inputs,
outputs cross-checked against the CPU results). **These cells were
measured on the 0.11.6 binary and have not been re-run since** — they are
kept for the cross-device comparison, not as current-release numbers:

| benchmark | jax CPU (M5 Max) | metaljax (0.11.6) | RTX 4090 |
|---|---:|---:|---:|
| gemma3_1b_flax_call | 84.6 | 35.3² | 4.0 |
| gemma3_4b_flax_call | 586.5 | 68.8² | 11.2 |
| gemma3_12b_flax_call | 2178.3 | 153.1² | —¹ |
| gemma2_2b_keras_jax | 156.9³ | 2.7³ | 10.9 |
| gemma4_2b_bf16 | 505.8³ | 2.8³ | 2.5 |
| maxtext 2.5B train step | 101066 | 11606⁴ | —¹ |

¹ exceeds the 4090's 24 GB VRAM; the M5's 128 GB unified memory runs
gemma3_12b (23.5 GB of bf16 weights) where the discrete GPU cannot.
² the imported modules contain one plain `stablehlo.dot` (the logits
matmul), which the native plugin declines by design (jax never emits
it); measured with that one op rewritten to the equivalent
`dot_general`, validated end-to-end against CPU references from the
pristine modules.
³ VACUOUS under the suite's seeded inputs: both are generate-loop
programs whose while-loop runs zero iterations, so no forward pass
executes on any backend — the cells measure loop-condition + state-copy
overhead only. Kept for completeness.
⁴ compiled whole-graph; ~9× CPU.

Correctness vs CPU on identical inputs: the gemma3 family diverges
≤3.8 % in bf16 KV-cache tensors (a few bf16 ULPs across 26+ layers) —
the 4090 shows the same divergence class vs CPU (≤4.2 %), so that's
cross-backend bf16 numerics, not a backend bug. maxtext NaN placement
matches CPU exactly on all 11 NaN-carrying outputs.
