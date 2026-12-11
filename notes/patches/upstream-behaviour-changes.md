# Upstream behaviour changes v0.32.4 -> v0.32.5 a consumer must re-validate

File references are to the fork integration `vendor/0.32.5` (0866dfbd, tree
eecf562f) unless noted; plugin sites are in `plugin-native/`.  Bundles named
below are under `~/.cache/metaljax-bench/`; the working record (logs,
probes) is `~/.cache/metaljax-bench/mlxrebase-0325/`.

## API breaks the plugin had to port

| change | plugin sites |
|---|---|
| `fast::scaled_dot_product_attention` takes `window_size` before `mask_mode` (sliding-window attention, #4734) | `runtime/emits.cc:215`, `runtime/mla.cc:445` (pass `-1`) |
| `env::get_var` removed; variables go through `config::get` (#4647) | none in the plugin; fork branch 03's `MLX_DISPATCH_TRACE` switch moved to `getenv` (a `config::get` from a command-buffer completion handler aborted processes at exit) |
| version 0.32.5 in the vendoring scripts | `scripts/vendor_mlx.sh:81`, `third_party/mlx/workspace.bzl:7`, `hatch_build.py:15` |

## Semantics that changed

| change | what the plugin does | checked |
|---|---|---|
| `config::get` caches the FIRST caller's default for an unset variable (#4647) | fork branch 27 returns each call's own default; the plugin sets its variables before MLX reads them | MLX test `test_default_is_per_call` fails on vanilla, passes on the fork; `MLX_SDPA_PAD_HEAD_DIM` (row 16) not run |
| budgets `MLX_MAX_OPS_PER_BUFFER` / `_MB_` read through `config::get` at the first `needs_commit`, not at device build | none (set before first use); fork branch 29 caches them per command buffer | budget test (`probes/b29/budget_test3.cpp`) passes on the fork |
| gemv_t re-tiled for K >= 256 with few simdgroups (#4850): bm 4 / bn 2 below N = 1024, bn 8 for a large matrix | proj-pack tile mirror and policy updated (inventory below) | execute_test `_p43`: order-key forms bit-identical, crossing forms within 4.7e-7 (bundle c152aaff) |
| the slice-chain arm of the stacked relayout now accumulates in a different order from the relayout's `gather_mv` (#4850, plus fork 02 at K >= 8192) | the relayout check holds each arm to an empirical f64 margin (2 eps sum|x||w|; worst output 0.27x at K = 8192, 0.11x at K = 512) | relayout-ON output bit-identical to the 0.12.0 bundle on the row-10 o-proj shape (frozen-0120rc2-07ccf7b6 vs frozen-j0121-mlx-eea142e0) |
| SDPA routing: `sdpa_split` for 32 < Tq*G <= 128 (#4723), D = 512 vector arm, sliding window (#4734) | `KernelMoves` (metal_sdpa.cc) mirrors the routes and declines a GQA move that would change the 2-pass block count | execute_test GQA forms: 13 programs bit-identical and equal to jax-CPU |
| NAX routes added for quantized matmul (qmv_mma, staged qmm_t split-K) and attention; all f32 routes gated on `enable_tf32()` | `MLX_ENABLE_TF32=0` forced by `METALJAX_MATMUL_PRECISION=high` (default) | `tests/test_f32_nax_guard.py`: 4 f32 cases within 1e-5 of CPU; each fails under `=default` |
| `is_main_thread()` is the process main thread (#4936) | none needed (plugin GPU streams are its own; first MLX touch is on the main thread in practice) | `tests/test_first_touch_thread.py` passes (specialized loop on worker threads) |
| scheduler back-pressure moved to `Scheduler::wait_for_capacity` (#4882, #4885), same threshold (10) | none | tests/ and texmo pass; not separately checked |
| no-copy buffers no longer join residency sets (#4883) | none (zero-copy ingest) | ingest_test 0 failed |
| E8M0 scale decode maps 0xFF to NaN (#4756) | fork branch 30 keeps the semantics without the per-scale select | `test_e8m0_scale` 3/3 on fork and vanilla; outputs bitwise equal to vanilla |
| a size-1 constant baked into a compiled kernel: `-0.0` printed as the integer literal `-0` (= +0.0); complex parts printed with 7 digits, `-0` and bare `nan` (not fixed by #4511, which covers real constants) | fork branch 31 prints `-0.0`, NAN / INFINITY macros and max_digits10 for real and complex parts | MLX `test_compiled_constants` fails on vanilla, passes on the fork; plugin `tests/test_negative_zero_constant.py` fails on SDK r8 (bundle c152aaff, rank 0 f32 / f16 / bf16), passes on SDK r9 (bundle 9c0df967) and, with the plugin guard below, on both r8 and r9 (bundles ec507765, 320fc1ea). Side effect: given a true -0.0 literal the Metal compiler folds `x + (-0.0)` to `x`, so a denormal x stays unflushed (GPU compiled 1e-40, eager 0; `probes/out/b31ftz-*.out`), which moved 9 unit-add-window rows of `tests/test_reduction.py`. Resolved in the plugin: its literal guard refuses any -0.0 (complex parts included), so the add is computed as in 0.12.0 and only the sign of zero changes; the c64 and f16 neg0-init rows, strict xfails in 0.12.0 only for the lost sign, now pass (moved to `test_unit_add_window_neg0_init_col`), the f32 one stays xfail (its denormal) |
| Metal expm1 adds the second Cody-Waite term (#4780) | f32 uses MLX's expm1 only for |x| < 0.25 (term is 0 there); complex uses the plugin's own helper | not separately checked (f16/bf16 may move by one ULP) |
| left / right shifts saturate on overflow (#4694) | the plugin passes in-range shift amounts | tests/ pass (RNG bit-exact) |
| FFT over size-1 axes shares the input buffer (#4705) | covered by the plugin's unit-length rewrite | tests/test_complex.py passes |

## Speed changes (measured)

| what | numbers | measured on |
|---|---|---|
| host encode per GPU primitive (`probes/dispatch_cost.py`, async_eval of 4000 chained adds, indicative) | v0.32.4 vanilla 1014 ns, v0.32.5 vanilla 1075, v0.32.4 fork 783, v0.32.5 fork (27 merges) 841 | MLX builds of each tree (`probes/out/dispatch2-*.out`) |
| the same, branch 29's cache (interleaved, same tree, 6 draws each, indicative) | host encode 731-749 ns (median 741) vs 810-896 (854) without; end to end 1437.5 vs 1457.5 median, ranges overlap | `probes/out/dispatch4-*.out` |
| mxfp4 `gather_qmv`, K = 2880, 256 rows, 24 ops (`probes/r7pf/ops.py`, 6 interleaved rounds, indicative) | gate_up 91.7 / 100.5 / 94.4 / 92.5 ms, down 44.0 / 49.2 / 45.8 / 44.6 for v0.32.4 fork / v0.32.5 fork / #4756 hunk reverted / branch 30 | `probes/out/r7pf5-*.out` |
| row 7 prefill (gpt-oss-20b, gate cell) | 0.12.0 bundle 131.7 / 132.7 ms, bundle 216eb6a1 (v0.32.5, before branch 30) 143.9 / 144.2 ms; same dispatch and command-buffer counts (2971 / 19), GPU busy 118.0 vs 127.6 ms | `logs/jax0121/measure-2026-11-30` |
| texmo primitives per training step (untimed) | db11-b64l256 158.09, db02-b4l1024 136.47, db18-b128l128 159.03 -- identical on the 0.12.0 bundle and v0.32.5 bundles | `plugin/cnt/` |

## Plugin sites that mirror an MLX internal (re-read at every rebase)

| site | MLX rule mirrored (v0.32.5 + fork) | status |
|---|---|---|
| `metal/metal_proj.cc` `TileOf` / `Tile::OrderKey`; execute_test `_gemv_band` / `_gemv_order` | `gemv_axbpy`: gemv_t (#4850 few-simdgroup tiles, fork 02 floor) and gemv (non-T: bm 1 at K <= 64 and K >= 16N); per-output K order fixed by (bm, sm) for gemv_t, (bn, sn) for gemv | current; whole tile drives the pack policy, the order key the bit contract |
| `metal/metal_stacked.cc` `TileFor` | copies gemv_axbpy's kn tile with fork 02's floor | STALE: the stacked reads run `gather_mv`, which has neither the floor nor #4850 (byte-identical since v0.32.4); affects only which stacked packs are chosen at K >= 8192, 2048 <= N < ~15,900, never bits; open |
| `metal/metal_sdpa.cc` `KernelMoves` | `has_fused_kernel` / `use_split` / `use_fallback`, the 2-pass route and its block count | current |
| `runtime/mla.cc` (kernel and `MlaKernelEligible`) | term-for-term replay of `sdpa_vector`; head-dim set | kernel unchanged for window -1; eligibility narrower than MLX's set (speed only) |
| `metal/metal_stacked.cc` relayout, `metal_recognize.h` relayout contract | relayout reads through `gather_mm` | f32 reorder class against the slice chain (above) |
| `metal/metal_client.cc` budgets and precision | `MLX_MAX_OPS/MB_PER_BUFFER`, `MLX_ENABLE_TF32`, `MLX_METAL_GPU_ARCH` read via `config::get` | current |
| error texts (`metal_attempt.*`, `runtime.cc`, `control.cc`, `memory.cc`, tests) | allocator / command-queue / shared-event / command-buffer failure strings | unchanged in v0.32.5 (each present verbatim) |
| `%.7g` constant baking guards (`metal_lowering.cc`, `program.h`, `dtypes.cc`) | compiled.cpp constant printing | unchanged (common/compiled.cpp untouched) |
| `runtime/control.cc` back-pressure notes | MAX_ACTIVE_TASKS = 10 | moved to scheduler.cpp, same value |
| `metal/metal_proj.cc` `ReshapeIsView` | `prepare_reshape`'s copy decision | unchanged (flags after it changed, #4915) |

Full per-site list: `mlxrebase-0325/behaviour-risks.md` ("Inventory").

## Rows whose automatic projection-pack decision differs from 0.12.0

The decisions are from the tile model and the model logs' narration.  Timing:
row 4 is measured on the final bundle (below).  Row 7's "nothing" was its
fastest setting on an earlier v0.32.5 bundle (12.6 ms/token, against 13.1 with
K+V and 13.2 with that bundle's default Q+K+V; bundle 216eb6a1) and is not
re-measured on the final one.  Row 8 is not measured.  On 2026-12-01 the gate
cells of rows 7 and 8 would not start: the machine stood at 30.0-30.8 GB
claimed with no model process alive, against their fixed bar of 30 GB.

| row | group | 0.12.0 auto | now | 0.12.0's choice on the new bundle |
|---|---|---|---|---|
| 4 gemma4-E2B bf16 | k1536 512+512 | packed | nothing | `METALJAX_PROJ_PACK=kv` |
| 7 gpt-oss-20b | k2880 4096+512+512 | K+V | nothing | `=kv` |
| 8 Qwen3.6-35B-A3B | k2048 512+512; 512+512+256; 8192+512+512 | packed (8192 left alone) | nothing | only the 0.12.0 bundle (`=kv` also changes the row's 8192+4096+32+32 group) |

Row 4, bundle `frozen-j0121-int1-b174723d` against the 0.12.0 bundle on
jax 0.12.0.1, the battery cell, three interleaved draws per arm
(`logs/jax0121/measure-2026-12-01`):

| arm | decode ms/token | packs |
|---|---|---|
| 0.12.0 | 16.8 / 16.8 / 16.8 | 50, 2007 MB |
| new, auto | 16.2 / 16.2 / 16.2 | 47, 1998 MB (512+512 left alone) |
| new, `=kv` | 16.2 / 16.2 / 16.2 | 50, 2007 MB (0.12.0's grouping) |
| new, `=0` | 16.8 / 16.9 / 16.8 | none |

The 512+512 group is worth nothing on v0.32.5 either way; the other packs
still earn about 0.6 ms/token.  Prefill shows no arm effect: every arm, 0.12.0
included, has draws at 16.4-17.4 ms and draws at 24-27 ms.  The 64 recorded
token ids agree in all 16 cells; `=kv` generates 112 tokens where the other
arms generate 103.

## MLX quirks found on the way (not ours, not fixed in the fork)

* A code-0 E8M0 scale (2^-127) is flushed on the GPU: a code-0 block decodes
  to zeros, while the CPU gives 2^-127 * w;
  `mx.quantized_matmul(x, wq, mx.zeros((n, k // 32), mx.uint8), mode="mxfp4")`
  differs between `mx.gpu` and `mx.cpu` (fork and vanilla agree bit for bit).
* `dequantize_fp_x4` (fp_quantized_nax.h:363-364) multiplies the decoded
  scale by 2^14 (mxfp4) / 2^8 (mxfp8), which overflows to inf for codes
  >= 241 / >= 247, so zero elements there give NaN on that NAX path (read,
  not run).
* `scheduler::wait_for_capacity` calls `allocator::over_memory_limit()`,
  which takes the allocator mutex on every eval step (#4882 / #4885): the
  other per-primitive host cost of v0.32.5, not changed (it guards the
  memory accounting the no-panic governor relies on).
