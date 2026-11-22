# Upstream behaviour changes v0.32.0 -> v0.32.4 a consumer must re-validate

(Fix round 1: the floor_divide row was wrong -- it claimed only the INT_MIN
corner could shift -- and the #4291 arg-reduce row was missing; both were
found by the plugin port's differential suites and are corrected below.)

For the plugin stage. File:line at v0.32.4 (36969c09) unless noted. "Plugin"
lines name the metaljax call sites known to be affected (from the q3 plan and
greps of `plugin-native/` at f1c6720).

## API breaks (the plugin will not compile until ported)

| change | where (v0.32.4) | plugin sites |
|---|---|---|
| `allocator::malloc` returns `allocator::Data` (owns the buffer); `allocator::free` and `array(Buffer, Shape, Dtype[, Deleter])` are gone; `array(allocator::Data, Shape, Dtype)` (#4634) | `mlx/allocator.h:65-106`, `mlx/array.h:72` | `runtime/runtime.cc:181-182`, `metal/metal_executable.cc:696-698` |
| `array::Data` is `allocator::Data`; `data->buffer` is now `buffer()`; `Deleter` alias moved to `allocator::Deleter` | `mlx/array.h:236`, `mlx/allocator.h:65` | any `array::Data` field access |
| `detail::compile_erase(CompileCacheWeakPtr, id)`; the compile cache is per thread (`static thread_local`), erase by weak handle (#4248) | `mlx/compile_impl.h:32-38`, `mlx/compile.cpp:415,1214,1247` | `runtime/compile.cc:170,182,186,218,220`, `runtime/program.cc:140` -- capture `compile_cache()` on the compiling thread |
| C++20 exported to CMake consumers (#3971) | `CMakeLists.txt` | plugin builds C++17 + `-Wno-c++20-extensions` (`runtime/BUILD:56-61`): verify the full plugin, not only the q3 syntax probe |
| `scripts/vendor_mlx.sh` asserts version 0.32.0 | `scripts/vendor_mlx.sh:126-127,147` | -> 0.32.4 |

Fork API kept with the same names: `metal::dispatch_stats()` /
`DispatchStats` (+ `slice_update_donated/copied`), `detail::EvalContext`,
`detail::eval_context()`, `array::is_donatable(bool through_stream_pins)`.

## Semantics to re-validate with the differential suites

| change | where | why it matters |
|---|---|---|
| `is_donatable()` false for a buffer the allocator does not own (#4634); the fork's `is_donatable(true)` follows it | `mlx/array.h:283-287`, fork `mlx/array.cpp` | zero-copy host ingest (`metal_client.cc:915`) is never donated; `DealiasOutputs` (`metal_executable.cc:396-413`) now treats a foreign output as held -> copies it. Consequence (review 2): host-ingest and host-callback staging blocks wrapped by mx::array(void*, deleter) without a copy (`metal_client.cc:920`, `host_callback.cc:295`) are never donatable, so the FIRST donated use of a device_put buffer copies (speed and transient memory, first step only, never values). Not measured; gate: one paired SHIPPED vs R4 first-step check of a device_put-initialised donated carry. Review 3: the plugin's `DealiasOutputs` also treats foreign-backed outputs (zero-copy host ingest, host-callback results) as held now, so it runs more span checks and may make more output copies, never fewer: a performance change only, values are unaffected |
| `floor_divide` is a floor for floats AND signed ints; new `FloorDivide` primitive (#4515 v0.32.3, #4642 v0.32.4). Through v0.32.0 the integer path was Metal's own truncating `/` (`mx.floor_divide(-7, 2) == -3`); now `-4` | `mlx/backend/metal/kernels/binary_ops.h:17`, `mlx/ops.cpp:3340` | **every** signed division with operands of opposite sign and a nonzero remainder moved, not only the INT_MIN corner: the plugin's stablehlo.divide/remainder relied on truncation and broke silently on the port-only arm (R1: `lax.div(-7, 2) == -4`, 9 `test_elementwise` int_div tests). Fixed in the plugin: `int_safe_div` (`runtime/ops_elementwise.cc`) corrects MLX's floor back to XLA's truncation (`q += (r != 0) & ((a ^ b) < 0)`, remainder from the floored one); unsigned operands unaffected. The non-negative index division in `ops_reduce.cc` is unaffected. msl_scan's `mj_div` is Metal's `/` and unaffected. Cost: a//b + a%b int32 1M 1.33-1.38x (noisy; gate re-measures) |
| `argmax`/`argmin` propagate NaN: a NaN wins the reduction, first NaN by index (#4291, v0.32.3). Through v0.32.2 the strict `>`/`<` compare meant a NaN never won | `mlx/backend/metal/kernels/arg_reduce.metal`, `mlx/backend/cpu/arg_reduce.cpp` | the plugin's window select (`select_and_scatter`, `select_and_gather_add`: max-pool backward/jvp) relied on NaN never winning and broke silently on R2 (14 tests: test_compare_order, test_weakorder, 10 f8 `test_pool_jvp_on_inf_free_grids`). Fixed in the plugin: `select_keys` / `select_arg` (`runtime/ops_reduce.cc`) map NaN to the select's losing extreme before the arg reduction, reproducing the pre-#4291 rule (select_and_scatter bit-identical to the v0.32.0 build; select_and_gather_add's inits compete against the winner's raw key, so a picked NaN stays picked as on v0.32.0, while a window holding a NaN and otherwise only -inf and padding, that starts with a real -inf, returns the inits' pair where v0.32.0 returned that -inf's (tangent 0 instead of the element's: a regression under a constant tangent, inside the NaN deferral); a closed form of XLA's loop tried in between was withdrawn for its cost). Cost on those arms (a window dimension past 64, or the folds off), vs the v0.32.0 build: 1.025-1.19x, one forced-off cell (the glob7 gradient) 1.42x in an unexplained slow mode (select round, `jax0120/select/perf/table-s3.txt`, `jax0120/select/review2/perf/table-r2.txt`). `kArgReduce` (jnp.argmax): its first-NaN override, written for v0.32.0, is redundant now (probe bit-identical, test ids unchanged) and was removed; with it, argmax rows measured 1.03-1.06x of v0.32.0 (MLX's NaN check), without it 0.58-0.95x |
| Sigmoid uses `precise::exp` (#4461) | `mlx/backend/metal/kernels/unary_ops.h:308-311` | eager/compiled sigmoid now agree; values move by ULPs. Probe through the plugin: no change in mismatch counts vs CPU (V0 = R2 = R4: sigmoid f32 25169/200009, fused 32367; plugin/out/semantics-V0.log vs fix1/plugin/out/semantics-R4.log) |
| compiled-kernel float constants printed with `max_digits10` (#4511) | `mlx/backend/common/compiled.h:40-42`; NOT `print_complex_constant` (`:53-60`), which still prints `digits10 + 1` = 7 significant digits | fixes MLX tally bug "%.7g rank-0 constant baking" for REAL constants only: f32/f16/bf16 constants in fused kernels are exact now (results may move by up to 1 ULP). It is NOT fixed for complex64: `print_complex_constant` keeps the 7-digit baking, so complex fused kernels keep the old 1-ULP error. NaN constants are printed as the `NAN` macro and lose their payload (and sign). The plugin's `RoundTripsAsLiteral` workaround (`metal/metal_lowering.cc`, keep a rank-0 constant out of the literal path unless it round-trips) therefore stays necessary for complex and NaN constants. Probe through the plugin: no change in mismatch counts vs CPU (V0 = R4: rank0-f32-random-chain 45/256, c64-chain 30/64) |
| compile_simplify no longer merges scalar OUTPUTS (#4658); fused `AsType` uses `cast_to` (#4351) | `mlx/compile.cpp` (compile_simplify) | touches the compile/fusion path of MLX bug #8 (compiled scatter-add) -- re-run `gap-1111/verify-values/p16.py` through the plugin |
| MSL 4.1 requested from the runtime compiler on macOS 27 (#4052) | `mlx/backend/metal/device.cpp:65-79` | metaljax's generated `metal_kernel` MSL (msl_scan) compiles as 4.1 there; this machine is macOS 26.6.2 -> 4.0 (same as v0.32.0's get_metal_version), unchanged |
| residency sets split into `ResidencySets` (#4211), per-set cap `MLX_RESIDENCY_SET_MAX_PCT` (default 5 %) | `mlx/backend/metal/resident.h:28-30`, `mlx/utils.h:210-217`, `resident.cpp:48` | wired-memory distribution changed: no-panic battery (rows 9/10/12/15/20) in the gate phase |
| eval cleanup on a throwing primitive (#3675, #4556) + stream errors (#3742) | `mlx/transforms.cpp` catch block, `mlx/error.h` | a failing eval now commits/syncs what it had encoded and a device failure is raised at the next encoder/synchronize |
| Fence::wait ends the encoding and waits on all mapped fences (#4689) | `mlx/backend/metal/fence.cpp:69,82`, `device.cpp:481-490` | cross-stream waits serialize more; perf A/B |
| Metal grid for strided scans (#4420, v0.32.3) fixes the row over-count only; the strided kernel's out-of-bounds read/write on views whose data is smaller than rows x stride (a sliced size-1 scanned axis, e.g. `cumsum(x[:, 7:], axis=0)` of a (1, 4096) array) is #4430, on main only -- **page-faults on vanilla v0.32.4**. The fork carries #4430 cherry-picked (branch 08 scan-grid-rows) | `mlx/backend/metal/scan.cpp`, `kernels/scan.h` | not reachable through the plugin (it hands scans contiguous copies; `scan_plugin_probe.py` 0/24 bad on V0/R3/SHIPPED); MLX-level only |
| `mx.export_function` format gained metadata (#3855): `.mlxfn` files written by 0.32.0 fail to import ("Invalid string size") | `mlx/export.cpp` | the canary assets `notes/data/mlx-cbuf-repro/*.mlxfn` no longer load (the plugin does not use import/export) |
| f32 GEMM on NAX still gated by `MLX_ENABLE_TF32`, default 1 | `mlx/utils.h:226` | the plugin keeps pinning `MLX_ENABLE_TF32=0`; MLX's own suite on this M5 fails ~1300 precision subtests identically on vanilla and fork |

## New environment knobs (defaults unchanged for the existing ones)

`MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` per-arch table unchanged
('s' = 50/50, `device.cpp:638-640`); `MLX_ENABLE_TF32` default 1;
`MLX_METAL_GPU_ARCH` read as before. New: `MLX_RESIDENCY_SET_MAX_PCT` (5),
`MLX_RESIDENCY_DEBUG`, `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`
(`resident.cpp:48`), `MLX_CONV_WINOGRAD`, `MLX_CONV_WINOGRAD_WORKING_SET`,
`MLX_CONV_WINOGRAD_TILE_BATCH` (`conv.cpp:75,99,1455`), `MLX_SDPA_PAD_HEAD_DIM`,
`MLX_SDPA_BLOCKS`, `MLX_SDPA_D512_MIN_KL`, `MLX_SDPA_VJP_{BLOCK,BQ,BK,FALLBACK}`
(`scaled_dot_product_attention.cpp:438,808,1023,1125-1645`). Fork knobs kept:
`MLX_DISPATCH_TRACE`, `MLX_MAX_MB_TRANSIENT_ONLY` (opt-in).

## Performance-relevant upstream changes (measure in the gate's A/B)

thin-M/N GEMM dispatch, `gemv_wide` (#3888; the fork's gemv-occupancy floor
still wins at M=1, K>=8192: `probes/out/gemv_occ-*.out`), SDPA changes,
Winograd conv, residency sets, ownership-gated donation.

Found after the rebase (2026-11-22), not by the port's A/B, which timed
steady state: #3981 (v0.32.1) gave `complex_t` implicit conversion
operators to `vec<T, 2>` in `kernels/complex.h`, part of the preamble of
every Metal source compiled at run time, and each cold compile became
about twice as slow (the preamble with one trivial kernel 29.8 ms on
v0.32.0, 95.6 ms on v0.32.4).  That is what made metaljax 0.12.0a1's
first calls 1.6-2.1x slower than 0.11.9's with a cold OS cache of
compiled Metal sources.  Fork branch 32 (`32-complex-explicit-vec-conversion`)
makes the conversion explicit: 41.4 ms.  About 11 ms a library remains
above v0.32.0 (#3970 and #4644 by the bisect; not isolated).
