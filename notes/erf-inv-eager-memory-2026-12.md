# jax 0.12.1's inline erf_inv costs eager programs memory

**Status (2026-12-01): a known cost of the 0.12.1 stack, not fixed in the 0.12.1
candidate.** Random initialisation of a large array (`jax.random.normal`,
`truncated_normal`) in a program the plugin runs eagerly holds about 15 f32 copies of the
array at its peak, against 5-6 on jax 0.12.0.1. A plugin pass that halves the cost was
written and reviewed twice; both reviews found cases where it makes memory worse, so it
is not in this release. Workaround: `JAX_ACCURATE_ERF_INV=false` (jax's own switch).

Working record: `~/.cache/metaljax-bench/logs/jax0121/pregate/maxtext-mem/` (the triage)
and `.../logs/jax0121/eagerlive/` (the pass, its two reviews, their repro programs).

## What happens

jax 0.12.1 turned `jax_accurate_erf_inv` on by default (`jax/_src/config.py:2531`,
`jax/_src/lax/special.py:935`). `erf_inv` is no longer one `chlo.erf_inv` op: jax
expands it inline into about 60 f32 ops (an upcast from bf16, log, abs, compares, nine
`select`s of two splat coefficients each, an eight-step `fma` chain, sqrt), and it emits
all nine selected coefficient tables before the chain that reads them.

A compiled frame fuses this into kernels and holds no table. An eager frame's flush
(`runtime/program.cc` `eager_flush`) settles every slot the tape has emitted so far, so
at the flush cadence of a large array all nine full-size tables are alive at once, and
MLX's buffer pool follows the peak (`flush_bound`, rule 3). The extra memory is Metal
buffers only; host memory does not move.

Which programs run eagerly: mains over the compile bytes gate. The gate charges every
intermediate of the traced main (`main would trace 176418 MB > 65536 MB` for the
synthetic below, about 290 x the array), which comes to about 1.16 KB per parameter for
a flax-style init: an init of 5.3M parameters compiles, inits of 133M and 668M
parameters run eagerly. MaxText runs its random init (`jit_create_sharded_state`) twice
in `load_params`, before it restores the checkpoint.

## Measurements

E is one f32 copy of the array being initialised. Peak footprint is `/usr/bin/time -l`;
live is the plugin's flush meter (`METALJAX_MEMDBG=1`).

`qwen3-06b-maxtext` (the battery's decode cell), peak footprint, all at the tail of the
init phase; decode and compile sit at 5-5.7 GiB on every stack:

| stack | peak GiB |
|---|---|
| released 0.12.0 (jax 0.12.0.1) | 10.39 |
| + the fold fix | 10.45 |
| + MLX v0.32.5 | 10.3 |
| the 0.12.1 candidate (jax 0.12.1) | 16.6-16.7 |
| the candidate, `JAX_ACCURATE_ERF_INV=false` | 10.24 |

`maxtext-qwix-int8` reads the same (16.6 against 10.0 with the flag off). The other
benchmark stack shows no growth on its decode rows (gemma4-e2b-bf16 16.6 GiB on both
stacks, gpt-oss-20b 34 against 35). The generated text does not change with the flag on
the decode rows (the restore overwrites the init); the train row's first loss does
(228.3501 against 228.2712), since the flag changes the drawn values.

A synthetic eager init, `jit(variance_scaling(1, fan_in, truncated_normal))` of one bf16
table on the candidate:

| table | E, GiB | accurate erf_inv: live / footprint, GiB | flag off: live / footprint |
|---|---|---|---|
| 151936 x 1024 | 0.58 | 8.69 / 10.97 | 3.48 / 6.48 |
| 151936 x 2048 | 1.16 | 17.39 / 21.70 | 6.08 / 11.55 |
| 102400 x 2048 | 0.78 | 11.72 / 14.70 | 4.69 / 8.65 |

Peak live is 15.0 x E against 5.2-6 x E: proportional to the largest array initialised,
not to the total weights.

Not measured, extrapolated from the synthetic: row 15 (two 2.32 GiB tables) would raise
its init peak from about 45 GB to 55-66 GB, under its later peak (64-80) and its 92 GB
guard; row 10 would gain 6-9 GiB on its init peaks (to about 66-70), under its restore
peak (91-107). `siglip2-so400m` reads 23.6 GiB on the candidate and 16-17 GiB with the
pass below, so it probably pays the same cost; its 0.12.0 peak was not recorded.

## The pass that is not in this release

`Lowering::SinkPass` (branch `j0121-eagerlive`, not merged): move a pure elementwise tape
entry down to just before its first reader when a cost model says memory cannot rise.
What it gave: peak live 15 x E -> 8 x E on the synthetic; `qwen3-06b-maxtext` 16.6 ->
12.3-13.0 GiB; `siglip2-so400m` 23.6 -> 15.9-17.0 GiB. The rest of the gap to 0.12.0 is
the expansion itself (about five full-size f32 values and four masks stay alive across
its polynomial), which no reordering removes.

Results never changed: bit-identical Metal outputs with the pass on and off over
tests/ (10,663 outputs), execute_test and eager stress programs, and, on the round-1
binary, the light model rows' token streams and the pinned jax suite (identical to the
candidate's run id for id).

Memory is where it failed, twice:

* Round 1 charged a kept-alive operand its own bytes. An MLX slice or transpose is a
  view that pins its whole base buffer: sinking a widening op of a small view of a large
  array raised peak live from 2,052 to 2,560 MB on a reviewer's program.
* Round 2 fixed that and kept the literal order's flush positions through a new
  per-entry cadence field. Its review found: a scatter that carries a neutral payload
  was counted as free (+16 MB at every flush between); a flush that fell before the
  first unmoved entry was dropped, so a while body lost its per-iteration flush while
  `run_while` still treated the body as self-settling and skipped its in-flight bound
  (peak footprint 393 -> 1,371 MB on a small loop: an exposure under the no-panic
  contract); a moved binary op of two scalar-broadcast operands was credited its
  logical size although MLX allocates one element; flushes that mapped to the same
  entry merged. The eager init it was written for also ran about 2.6 % slower at one
  size.

Each round's fix opened a new hole in the interaction between tape order, the flush
accounting and what MLX really allocates. That is a design job, not a release-week
patch.

## Options from here

1. Let large elementwise inits compile. The bytes gate charges every intermediate
   although a fused elementwise island holds none; a gate that charges such an island
   its inputs and outputs would compile these mains, and the cost disappears. It changes
   compile decisions, so it needs its own measurements.
2. Fuse single-shape elementwise islands inside eager mains (also cuts dispatches; the
   row-10 init takes about 83 s per call). Needs a bit-identity argument for fused
   against eager kernels.
3. The sink pass, redesigned: flush points owned by the runtime instead of mapped at
   lowering, and costs taken from what MLX allocates.
