# texmo's gate: some model draws overflow (big10-b8l256, 2026-12-01)

`plugin-native/texmo_gate.py` draws a new random model for every
configuration on every run.  During the MLX v0.32.5 rebase one
configuration, big10-b8l256 (`bits.4.oh+bp|gru.1024`, batch 8, length 256,
f32), returned every float output NaN on Metal against a finite CPU
reference: once in 50 fresh draws on each of two v0.32.5 bundles, and in 0
of 50 on the released 0.12.0.  This note records what that was.  Working
record: `~/.cache/metaljax-bench/logs/jax0121/big10-nan/` (driver and
tools under `tools/`, results `paired.jsonl`, `summary.txt`, per-dump
determinism and probe logs).

## It is the model draw, on 0.12.0 too

A dump (`texmo_gate.py --dump`: the StableHLO module, its inputs, the CPU
outputs and the sensitivity) reproduces one draw exactly, so the same 300
dumps were replayed on the released 0.12.0 bundle
(`frozen-0120rc2-07ccf7b6`, MLX v0.32.4) and on the final MLX v0.32.5
bundle (`frozen-j0121-mlx-320fc1ea`), each replay in a fresh process, three
replays per dump on the new bundle (1,160 replays).

| | 0.12.0 finite | 0.12.0 NaN |
|---|---|---|
| **v0.32.5 finite** | 299 | 0 |
| **v0.32.5 NaN** | 0 | 1 (dump d190) |

* The two bundles agree BIT FOR BIT on all 300 dumps (one sha256 over the
  20 outputs), NaN or not; so do the three replays of every dump, and 30
  replays of each kept dump.  Nothing here is nondeterministic and nothing
  differs between MLX v0.32.4 and v0.32.5 on this program.
* The cause is exploding gradients.  The configuration (a 1024-wide GRU, 8
  Adam steps at lr 0.01 through a 256-step recurrence) is chaotic: on d190
  Metal's largest GRU-weight gradient goes 1.8e13, 1.0e19, 3.3e35 over
  steps 2-4 and overflows at step 5; one non-finite element makes
  `clip_by_global_norm` NaN and with it every parameter, `mu` and `nu`
  (the one "surviving" output is Adam's int32 step counter).  CPU and Metal
  split at step 2 by 4e-4 in the loss (7.77538 against 7.77578), ordinary
  rounding amplified.
* The CPU backend does the same on other draws: on d060 the CPU reference
  itself is all NaN while both Metal bundles are finite and identical.
* Rates in 300 draws: Metal NaN 1, CPU NaN 1, NaN on v0.32.5 only 0 (95 %
  upper bound about 1 %).  The earlier unpaired counts (0 of 50 against 1
  of 50) were noise at this rate.
* Run-time switches on d190: msl_scan off, compile off, no_fuse, command
  buffers of one primitive or 1 MB, recognizers off, loop specialization
  off all give the SAME NaN bits; the two other matmul precision modes give
  finite values with different bits (different GEMM kernels: another draw
  of the same lottery).

Reproducer kept: `big10-nan/dumps/d190` with `tools/rm.sh <bundle> <dump>`
(about 1 s; 9,652,274 non-finite values on either bundle).  The first
non-finite step was located with a re-traced copy of texmo's chunk
(`tools/probe.py --scan`), which reproduces the CPU reference exactly and
the Metal failure step; that the dumped module fails at the same place is
inferred from its own two NaN losses.

## What it says about the gate

* For this row the gate checks little more than finiteness: Metal's
  scale-normalised distance from CPU is order 1 (median 1.86, max 10.1 in
  300 draws) and passes only because the tolerance is sensitivity x 500
  (about 900).
* `dump_one` computes `sens = max(sens, d / sc)`; when the +1 ULP perturbed
  CPU run goes NaN, `d` is NaN and Python's `max(0.0, nan)` returns 0.0, so
  the sensitivity silently reads 0 and the tolerance falls back to 2e-3.
  One draw in 300 (d155) FAILs that way with worst = 1.07, the ordinary
  distance for this row: an artifact, not a disagreement.  Not fixed here.
* The documented lottery rows (mid03-b16l256, about 1 run in 25;
  db08-b4l1024, about 1 in 100; every FAIL worst=inf) were not examined;
  the same mechanism is the likely one, and the paired-dump method above is
  how to check it.

Open, for a decision: whether the gate should recognise an unstable draw
(a non-finite CPU reference, a non-finite perturbed run, or gradients near
the f32 maximum) and redraw instead of reporting a FAIL that a rerun
clears.  Today's rule is rerun-and-report.
