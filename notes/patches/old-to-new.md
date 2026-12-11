# Fork series vendor/0.32.4 (3c94b582) -> vendor/0.32.5

Base v0.32.5 = cfc675e9. Integration vendor/0.32.5 = 0866dfbd43fba09156103893f5b87e6815bd351a (tree eecf562fd449e12ac049d40e201bedd34bc955e5): 32 first-parent `--no-ff` merges in the order of series.txt (vendor/0.32.4's order minus the six dropped branches, then the new 27, 28, 29, 30, 31, 32), test-file unions at 20 and 22 as before, and a hand union at 29 (device.cpp/.h: 06's transient-only size test and 29's per-buffer budget cache). The 27-merge integration of round 1-3 is kept as tag vendor-0.32.5-r3 (bba75061, tree ec3a70cf). Built and tested 2026-11-30 (README.txt, branches.tsv).
Starting point reproduced first: merging the 32 fix-0.32.4 branches onto v0.32.4 with the same tool gives tree af5c9ad4, = shipped vendor/0.32.4 (logs/repro-0.32.4.log).
Evidence for the drops: `drop-evidence.txt`. Each kept branch's port and reading: its `NN-<name>-pr.md`.

| old patch / branch | old head | disposition | new | new head |
|---|---|---|---|---|
| 01 fix-0.32.4/temporary-fence-tracking | b5a9f8f75 | carried clean (cherry-pick, same diff) | 01 | 9e46f2b57 |
| 02 fix-0.32.4/gemv-occupancy | 301dd0d9d | RE-DONE on top of upstream #4850 (b835fb31) | 02 | b971d0673 |
| 03 fix-0.32.4/dispatch-counter | 27c21b7f2 | carried; the MLX_DISPATCH_TRACE switch re-ported to getenv/atoi (env::get_var removed by #4647; a config::get re-port aborted at exit) | 03 | 148e1789b |
| 04 fix-0.32.4/donate-through-stream-pins | 93adc0d8a | RE-PORTED: 03->04 stack rebased, one union in end_encoding | 04 | b93579b46 |
| 05 fix-0.32.4/skip-empty-finalize | f0e742f82 | carried (stacked on the new 04); comment and message updated | 05 | a0a4db435 |
| 06 fix-0.32.4/transient-byte-cadence | c848cfe56 | RE-DONE on the config module (#4647, a5f79fdd) | 06 | f1b262603 |
| 07 fix-0.32.4/scan-nan-propagation | 1a3067038 | RE-RESOLVED: CPU half against upstream #4912 (5598dfa0) | 07 | 12ff8ad0d |
| 08 fix-0.32.4/scan-grid-rows | 134b4dd1d | test commit only (#4430 is in v0.32.5) | 08 | 7d538bff8 |
| 09 fix-0.32.4/view-misaligned-offset | fe81911b2 | carried (3-way, same +/- lines) | 09 | 4c81c6492 |
| 10 fix-0.32.4/fft-four-step-large | 9e214619b | carried clean (test only) | 10 | cb6ca8f35 |
| 11 fix-0.32.4/concatenate-large-offsets | a22263bec | dropped: upstream #4758 df46f5842 is in v0.32.5, patch-id identical (drop-evidence.txt) | -- | -- |
| 12 fix-0.32.4/pad-large-offsets | 09426507a | dropped: upstream #4744 afc03c511 is in v0.32.5, patch-id identical (drop-evidence.txt) | -- | -- |
| 13 fix-0.32.4/fft-partial-threadgroup-bounds | a22dbc714 | dropped: upstream #4740 56c2bf923 is in v0.32.5, patch-id identical (drop-evidence.txt) | -- | -- |
| 14 fix-0.32.4/reduce-dispatch-grid-overflow | 2425cfe7e | carried clean (test only) | 11 | ceeaba96f |
| 15 fix-0.32.4/norm-softmax-grid-slices | 2c8c1eb5a | test commit only (#4717 is in v0.32.5) | 12 | df6c9b78a |
| 16 fix-0.32.4/irfft-bluestein-dc | 9b6c07745 | carried clean | 13 | 6b94d0509 |
| 17 fix-0.32.4/sort-partition-stride | ac36cd6f5 | dropped: upstream #4807 f06dd4dcb is in v0.32.5, patch-id identical (drop-evidence.txt) | -- | -- |
| 18 fix-0.32.4/reduce-large-offsets | 857010d3f | carried (test only; union in test_reduce.py) | 14 | 7bc2ad73c |
| 19 fix-0.32.4/gather-scatter-data-size | 11b3bb64c | dropped: upstream #4724 06122f8bc is in v0.32.5, patch-id identical (drop-evidence.txt) | -- | -- |
| 20 fix-0.32.4/conv-bounds-int-overflow | 525124210 | carried (test only; union in test_conv.py) | 15 | ad246a4bc |
| 21 fix-0.32.4/layer-norm-fill-loop | 0145bb569 | dropped: upstream #4772 93e65c0b1 is in v0.32.5, patch-id identical (drop-evidence.txt) | -- | -- |
| 22 fix-0.32.4/sort-signed-offsets | 3618959af | carried (3-way, same +/- lines) | 16 | 673365d0d |
| 23 fix-0.32.4/sort-axis-64bit-index | f9cc23116 | carried clean | 17 | 3d15545ce |
| 24 fix-0.32.4/compiled-large-index-inputs | 3762a08ee | carried (union in test_compile.py) | 18 | d2d94d6da |
| 25 fix-0.32.4/complex-hypot | 0b5a02549 | carried clean (test only) | 19 | 33cad14da |
| 26 fix-0.32.4/complex-power-zero-base | 3b95a0c6e | carried clean | 20 | 3ef539998 |
| 27 fix-0.32.4/sort-row-count | 964680494 | carried clean (DEFENSIVE; carry-or-drop still the owner's call) | 21 | 8a801cffd |
| 28 fix-0.32.4/view-contiguity-flags | 773beddc0 | carried clean (test only) | 22 | a29dc6d4b |
| 29 fix-0.32.4/eval-exception-cleanup | 1fe34e50d | carried (3-way, same +/- lines) | 23 | b58629ec7 |
| 30 fix-0.32.4/command-buffer-error-persistence | fee94f88b | carried clean (test only) | 24 | 797aa786f |
| 31 fix-0.32.4/compiled-constant-names | 0d6cb50ab | carried clean (MLX bug #8, still unfixed upstream) | 25 | d735d4dde |
| 32 fix-0.32.4/complex-explicit-vec-conversion | ba9703ced | carried clean | 26 | 503f11d58 |
| (new) config::get default per call | -- | NEW fork fix for #4647's cached first default (checker item M1); merged as 27 on the lead's decision (Q1) | 27 | 25e29f3f3 |
| (new) mx.fma primitive | -- | NEW feature for the jax 0.12.1 port (fused single-rounding fma); lead request | 28 | a23ce7cef |
| (new) command-buffer budget cache | -- | NEW: needs_commit reads its budgets once per command buffer (round-1 Q-B, +60 ns/primitive); stacked on 03; lead request | 29 | 78641e982 |
| (new) branchless E8M0 scale decode | -- | NEW: keeps #4756's 0xFF -> NaN without its per-scale select (row 7 prefill); lead request | 30 | 0bfbf0510 |
| (new) compiled negative-zero constant | -- | NEW: a -0.0 (and complex parts) baked into a compiled kernel keep their value; integration review | 31 | 56e5333bd |
| (new) gather_front whole-row slices | -- | NEW (2026-12-11): the Metal gather's whole-row shortcut is taken only for whole-row slices (a row-sized window returned row `idx`); semantics review of 0.12.1 | 32 | cf7b8d0ca |

Renumbering: the six dropped branches leave the series, so every number from 11 on moves (old 14 -> 11, 15 -> 12, 16 -> 13, 18 -> 14, 20 -> 15, 22..32 -> 16..26).
