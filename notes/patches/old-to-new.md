# Fork commits on vendor/0.32.0 (aa61b39e) + encerr -> v0.32.4 series

Base v0.32.4 = 36969c09. Integration vendor/0.32.4 = 3c94b582 (tree af5c9ad4; 2026-11-22: 32 complex-explicit-vec-conversion merged --no-ff on top with every merge rebuilt, so the head does not descend from d5cc882a, and the tree after merge 31 is unchanged; before that d5cc882a, tree 7f35b83e: final integration 2026-11-21 re-merged all 31 after message-only rewords of 22 and 31 -- tree identical to a745bbd8; before that a745bbd8: fuse8 added 31 compiled-constant-names, merged --no-ff on top of f90d08f3 -- MLX bug #8; before that f90d08f3, tree c1746c33: fix round 4 re-merged all 30 after message-only fixes on 08/27, a test commit on 04 and 05 rebased onto it -- library tree identical to 2daef43c, only python/tests/test_memory.py differs; round 3 was 2daef43c, tree 61a7fc34; fix round 2 re-merged 27-30 after the 27/29 message fixes, tree unchanged -- fix round 1 was 5ecdf356, same tree; round 0 was f45685fd, tree 829a9962).
Evidence for "in tag": `drop-evidence.txt` (git tag --contains, patch-id,
reverse-apply of the code on the tag). Evidence for "superseded":
`vanilla-probes/` (fork test passes on vanilla v0.32.4).

| old patch / branch | fork sha | disposition | new | new head |
|---|---|---|---|---|
| (direct) #4099 cherry-pick | 36a9cf468 | dropped: in v0.32.1, patch-id identical to 7e8b4ccc | -- | -- |
| 0002 fix/temporary-fence-tracking | 72729f3ef | carried clean (+trailer) | 01 | b5a9f8f75 |
| gemv fix/gemv-occupancy | f228c4482 | carried clean (+Opus trailer after the original Fable 5 one); re-measured: still wins at M=1, K>=8192 | 02 | 301dd0d9d |
| 0004 diag/dispatch-counter | 4a5d6dbf2 | re-ported (mechanical: residency attach, `mutable`); = q3 trial/r2 body | 03 | 27c21b7f2 |
| 0005 fix/donate-through-stream-pins | 3eb41d5f2 | PORTED (allocator::Data pin word, is_owned, scope guard; #4689 does not replace the in-flight list); stacked on 03; fix round 1: acquire fence between holder count and pin word, stream index saturates to mixed past INT16_MAX; fix round 4: + test commit (in-flight read vs donated slice update) | 04 | 93adc0d8a (was d43dd0d87) |
| 0006 fix/skip-empty-finalize | 53659d2a1 | carried clean, stacked on 04 (needs ended_fences_); fix round 4: rebased onto the new 04, range-diff identical | 05 | f0e742f82 (was ae94381a4) |
| 0007 fix/transient-byte-cadence | 03309193c | re-ported (utils.h adjacent additions), now cut from the tag | 06 | c848cfe56 |
| cumnan fix/scan-nan-propagation | 9773153b7 | SHRUNK to the delta over #4047 (fork test fails on vanilla gpu+cpu; CPU f16/bf16 NaN -> 0 on vanilla) | 07 | 1a3067038 |
| cumnan fix/scan-grid-rows | 417d56fed | grid over-count = #4420 (v0.32.3) and broadcast rows: in tag; the size-1-slice out-of-bounds is upstream #4430 (main only) -> **#4430 cherry-picked (-x)** + fork test (strengthened: fails on vanilla gpu). Round 0's 'superseded' was wrong; fix round 4: message only (#4430's own test is flaky on vanilla) | 08 | 134b4dd1d (was 8646bea66) |
| misview fix/view-misaligned-offset | 6e66b15b6 + 0e4a10072 | SHRUNK to the remainder over #4585 (CPU half + contiguous copy; one commit) | 09 | fe81911b2 |
| 0013 fix/reshape-contiguity-flags | 247642703 | dropped: #4589 in v0.32.4, patch-id identical; no fork test | -- | -- |
| 0014 fix/fft-four-step-large | 6c2f32716 / f3061e887 | #4013 dropped (v0.32.1, identical); fork test carried | 10 | 9e214619b |
| 0015 fix/concatenate-large-offsets | cc720dd0c | replaced by upstream original #4758 df46f584 (cherry-pick -x) | 11 | a22263bec |
| 0016 fix/pad-large-offsets | 57ee713fe | replaced by #4744 afc03c51 (-x) | 12 | 09426507a |
| 0017 fix/fft-partial-threadgroup-bounds | d7cebeec6 | replaced by #4740 56c2bf92 (-x) | 13 | a22dbc714 |
| 0018 fix/reduce-dispatch-grid-overflow | 1588b4c58 / 56a4765f7 | #4437 dropped (v0.32.4); fork test carried | 14 | 2425cfe7e |
| 0019 fix/norm-softmax-grid-slices | 1fb60b933 / 66065f92a | replaced by #4717 b996a43f (-x); fork test re-attached | 15 | 2c8c1eb5a |
| 0020 fix/irfft-bluestein-dc | e4759c5ac | carried clean | 16 | 9b6c07745 |
| 0021 fix/sort-partition-stride | 319197664 | replaced by #4807 f06dd4dc (-x) | 17 | ac36cd6f5 |
| 0022 fix/reduce-large-offsets | 8a582bf99 / 7f75b47cc | #4549 dropped (v0.32.4); fork test re-attached (hand placement) | 18 | 857010d3f |
| 0023 fix/gather-scatter-data-size | 18861c21f | replaced by #4724 06122f8b (-x) | 19 | 11b3bb64c |
| 0024 fix/conv-bounds-int-overflow | 3a2b4fdae / fdb47ca18 | #4672 dropped (v0.32.4); fork test carried | 20 | 525124210 |
| 0025 fix/layer-norm-fill-loop | 0c6de8fba | replaced by #4772 93e65c0b (-x) | 21 | 0145bb569 |
| 0026 fix/conv3d-pad-temporary | 1d6b6ce7b | dropped: #4660 in v0.32.4 (code reverse-applies); no fork test | -- | -- |
| 0027 fix/complex-divide-smith | baada34b0 | dropped: #4644 in v0.32.4 (original in tag; later upstream edits on the same lines); no fork test | -- | -- |
| 0028 fix/sort-signed-offsets | aa6f5d931 / 0d592c83e / 605d7e64a | #4252 dropped (v0.32.1, identical); fork test re-attached (union); sort_row_loc carried; final integration: message only (v0.32.4 perf numbers added) | 22 | 3618959af (was 12d50adc3) |
| 0029 fix/sort-axis-64bit-index | 760852ab5 | re-ported (mechanical: single_dim refactor; message amended) | 23 | f9cc23116 |
| 0030 fix/compiled-large-index-inputs | 15e157e97 | carried (test union) | 24 | 3762a08ee |
| 0031 fix/complex-hypot | 4a67b0c4e / e57145416 | #4345 dropped (v0.32.3); fork test carried | 25 | 0b5a02549 |
| (new, carry-in 2) complex power zero base | -- | new fork fix: Metal complex 0**0 = 1 + MLX test | 26 | 3b95a0c6e |
| 0032 fix/sort-row-count | cbc659388 | carried as DEFENSIVE, re-cut from the tag in fix round 2 (no longer stacked on 17: its test passes without #4807), CI skip added (carry-in 3). **Test does not fail on vanilla v0.32.4** (review2-accounting/tests-A-vanilla.log; round 0 suite log :2852): the int row count is an out-of-range grid height that Metal presumably truncates to the right row count below 2**32 rows (hypothesis, not probed); the test is a regression test, not a detector. Carry or drop: decision for Oleg | 27 | 964680494 (fix round 4, message only; was 44fe8241d, before that 327802ccb) |
| 0011 fix/view-last-axis-stride | a6bd05341 | dropped: #4587 in v0.32.4; no fork test | -- | -- |
| 0012 fix/view-contiguity-flags | 569f86865 / e1764415c | #4588 dropped (v0.32.4); fork test carried | 28 | 773beddc0 |
| encerr fix/eval-exception-cleanup | c266fc158 (#3675), 3d1e0336c (#4556), 45b5be785 | #3675 dropped (v0.32.1, identical), #4556 dropped (v0.32.4, code reverse-applies); 45b5be785 carried clean (its report test still fails on vanilla; fix round 2: message corrected -- five tests, not six; the CPU-waits-on-GPU case is upstream's test_eval_exception_after_cross_stream_wait) | 29 | 1fe34e50d (was e5d92e26c) |
| encerr fix/command-buffer-error-persistence | 541fef368 | code dropped as SUPERSEDED by #3742 (fork test passes on vanilla gpu+cpu); test kept as test-only commit | 30 | fee94f88b |
| (new, fuse8) metaljax MLX bug #8 | -- | NEW fork fix: Compiled kernel names were ambiguous (constants concatenated without separator or dtype; tape input names concatenated), so the by-name library caches served one fused kernel for another; tests fail on vanilla v0.32.4 gpu+cpu, pass on the branch alone (fuse8/fix/mlxtests); final integration: message only (kernel-name sentence made literal) | 31 | 0d6cb50ab (was ce4e8d36a) |
| (new, mlxfix) slow runtime Metal compiles | -- | NEW fork fix: `complex_t`'s conversions to `vec<T, 2>` are explicit, its scalar conversion is restricted to scalars, and operators between a complex value and a vector are deleted (upstream #3981's implicit operators, in the header every runtime-compiled Metal source includes, made each cold compile about twice as slow); 5 subtests of test_custom_kernel_complex_vector_conversion fail on vanilla v0.32.4 gpu, all pass on the branch | 32 | ba9703ced |
| wip/intwrap | -- | NOT part of this rebase (decision) | -- | -- |
| mlx-0001 signal-abandoned-events-on-eval-failure (notes/patches, deleted by this change) | -- | never vendored; superseded by #3675 (v0.32.1); covered by test_async_eval_exception_signals_events, which passes on vanilla v0.32.4 (review2-accounting/tests-A-vanilla.log) | -- | -- |
| 0003 diag/split-instrumentation (notes/patches, deleted by this change) | -- | diagnostic, never vendored; retired (03 dispatch-counter is the vendored diagnostic) | -- | -- |

Old viewflags numbers 0011-0032 = `notes/patches/00NN-*.patch` (staged
viewflags diff); 0002-0007 = `notes/patches/000N-*.patch` on main.
Disposition rows still missing from the threshold table (carry-in 4): #4650
(95f8533a, negative-stride index; in v0.32.4): unreachable for the plugin
(reverse lowers as take/copy, flipped scatter is exact); #4769 (49366677,
addmm/gemv bias precision; main only, not taken): unreachable, the plugin
never calls addmm; #4641 (494c8a6c, split-K qmm f32 partials; in v0.32.4):
the v0.32.0 silent NaN is fixed by the base (`probes/out/qmm_splitk_mlx-*`).
