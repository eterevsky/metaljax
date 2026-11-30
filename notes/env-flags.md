# Environment flags

Every `METALJAX_*` / `MJDBG_*` flag read by the code. Categories:
**user knob** (safe to tune), **workaround-retest** (revisit on
macOS/MLX updates), **debug-bisect** (diagnosis only).

| flag | default | category | purpose |
|---|---|---|---|
| `METALJAX_CHUNK_MAX` | `16` | user knob | max loop iterations per compiled chunk (default 16) |
| `METALJAX_CHUNK_MAX_COST` | `1500` | user knob | only chunk bodies cheaper than this (default 1500) |
| `METALJAX_LOOP_INFLIGHT_MB` | `1024` | user knob | plugin-native: the device bytes a counted loop's submitted-but-unfinished iterations may hold before the host waits for the oldest (runtime/control.cc `LoopWindow`); 0 = the op-count cadence alone (the 0.11.8 behaviour) |
| `METALJAX_CLEAR_PERIOD` | `50000` | user knob | engine cache clear every N executes (default 50000); 0 disables |
| `METALJAX_COMPILE` | `1` | debug-bisect | =0 disables mx.compile everywhere |
| `METALJAX_COMPILE_OPTIONS` | `` | user knob | =ignore skips XLA compile-option validation |
| `METALJAX_DEBUG` | `` | debug-bisect | =1 logs loop/compile/msl decisions |
| `METALJAX_EAGER_FLUSH_MB` | `1024` | user knob | eager sync point every N megabytes of estimated result data |
| `METALJAX_EAGER_FLUSH_SYNC` | `1` | user knob | every Nth eager flush is a blocking one (the others `async_eval`) |
| `METALJAX_F64` | `error` | user knob | f64 policy: unset=strict (compute errors), downcast=f32 emulation |
| `METALJAX_FMA` | `None` | user knob | plugin-native only (0.12.1): how stablehlo.fma is computed. Unset = exact: f32 through MLX's fusing `mx::fma` (compiled in when the vendored MLX defines `MLX_HAS_FMA`; proven at first use, standalone and fused; the lowering has no static-shape requirement on this path, but neither a dynamic-shape nor a 2^31-element fma has been run -- and jax 0.12.1 never sends the first: jax.export targets VHLO 1.22, which has no fma, so an explicit lax.fma does not export and lax.fmuladd exports as a multiply and an add), f16 through the plugin's own proven kernel, bf16 declined. `kernel` = the plugin's one-op kernel for f32 too (exact, one dispatch per fma: the A/B switch for the fused path); there -- and wherever the MLX proof fails -- an f32 fma with a dynamic shape or 2^31 or more elements DECLINES, as on the port without the MLX path. `unfused` = `a * b + c`, two roundings (not CPU's answer; msl_scan declines) |
| `METALJAX_CSE` | `1` | debug-bisect | plugin-native only: =0 turns off the P30 tape CSE pass (`metal_lowering.cc CsePass`, and the splat-broadcast payload it enables); the literal tape is the A/B arm |
| `METALJAX_FOLD` | `1` | debug-bisect | plugin-native only: =0 turns off the P30 constant fold (`FoldConstants`: a REGION frame's argument-independent subgraphs evaluated once at lowering and stored as payloads) |
| `METALJAX_FOLD_MAX_MB` | `96` | user knob | plugin-native only: the largest single fold PAYLOAD entry; a bigger one is kept on the tape and its const inputs fold instead |
| `METALJAX_FOLD_TOTAL_MB` | `256` | user knob | plugin-native only: cap on the payloads one fold keeps, per region FRAME (a body, a cond, a branch), not per executable: every frame that folds holds its own |
| `METALJAX_FOLD_HOISTED` | `1` | debug-bisect | plugin-native only (0.12.1): =0 restores the 0.12.0 fold -- no hoisted constant capture is read as a fold leaf (jax 0.12 inlines scan bodies and XLA's parse hoists their constants into @main, row 10's regression), a size-1 payload the literal rule (`LiteralSafe`) rejects gives the frame's whole fold up instead of being kept on the tape with its size-1 cone, and payloads are stored as computed (no uniform-view rewrite). Not exactly the 0.12.0 fold since 0.12.1: the literal rule also refuses a -0.0 of any float width (the vendored MLX's rule), so a size-1 payload of rank >= 1 holding -0.0 gives up the frame's fold there too, and a rank-0 one rides in a one-element buffer |
| `METALJAX_FOLD_EVAL_MB` | `256` | user knob | plugin-native only (0.12.1): bound on the estimated peak of live intermediates a fold through hoisted leaves may evaluate at lowering (a branch that never runs is evaluated too); over it, that frame folds without the leaves (row 10's YaRN table: 130 MB). The `read N hoisted ... (evaluation peak X MB)` line under METALJAX_DEBUG gives the estimate. It bounds RESULTS (one result per tape entry, released at its last use), not a handler's own transients: exp2 builds about 25 result-sized intermediates, the half-precision trig ops an f32 copy each way |
| `METALJAX_FLUSH_CLEAR_MB` | `32768` | user knob | CAP on the pool an eager flush may leave cached; -1 disables the trim (P25 shipped this at 2048 as a fixed watermark; P27 made it a cap) |
| `METALJAX_FLUSH_FLOOR_MB` | `2048` | user knob | plugin-native only: watermark a flush falls back to when neither rule below grants more — P25's shipped value, i.e. the no-regression floor |
| `METALJAX_FLUSH_FOOTPRINT_MB` | `3/8 of RAM` | user knob | plugin-native only: process footprint an eager main's pool is trimmed to stay under (48 GB on a 128 GB machine); 0 disables the pressure rule |
| `METALJAX_FLUSH_MAIN_FLUSHES` | `8` | user knob | plugin-native only: hard flushes a program must have taken before it counts as an eager MAIN and may pass the floor; 0 grants it from the first flush |
| `METALJAX_FLUSH_EARN_MULT` | `2` | user knob | plugin-native only: the BENEFIT gate (P28) — a program may keep this many times the live-set SWING it has demonstrated, and never more than its own live-set high-water; 0 disables the rule, restoring P27's two-rule bound (which cost the two maxtext decode rows 17 GB / 11 GB of peak for no speed) |
| `METALJAX_INGEST_CLEAR_MB` | `8192` | user knob | plugin-native only: reclamation cadence of the host->device TRANSFER path, in megabytes ingested (0 disables); a model load reaches no other sync point |
| `METALJAX_INGEST_ADVISE_KB` | `1024` | user knob | plugin-native only: smallest transfer whose consumed source range is handed back to the OS after the staging copy (the no-panic contract's page-cache discipline); 0 disables |
| `METALJAX_KV_INPLACE` | `1` | debug-bisect | plugin-native only: =0 turns off the KV in-place rewrite (a while body that rebuilds a stacked cache carry from slices of it becomes a chain of `slice_update`s ON the carry, `metal_lowering.cc kv::`); the literal tape is the A/B arm |
| `METALJAX_INGEST_SWEEP_MB` | `64` | user knob | plugin-native only: smallest MAPPING the ingest-cadence page-cache sweep invalidates (a checkpoint shard is GBs, a framework resource file is not); 0 disables the sweep |
| `METALJAX_MLA_KERNEL` | `1` | debug-bisect | plugin-native only: =0 keeps the multi-span attention recognizer but runs its emit on the concat path (concat K/V/mask + MLX fused sdpa) instead of the B3 two-span kernel (runtime/mla.cc) -- the arm that prices the kernel alone |
| `MJDBG_MLA_SOURCE` | `` | debug-bisect | plugin-native only: =1 dumps each generated two-span attention kernel source at build |
| `METALJAX_STACKED_RELAYOUT` | `1` | debug-bisect | plugin-native only: =0 declines the stacked dot's RELAYOUT form (a stack whose contracted axes straddle the layer axis -- maxtext's attention out-projection -- is packed once per executable in its carried layout, B3); off, the slice chain runs as before (the sibling packs, `METALJAX_STACKED_PACK`, are a separate switch) |
| `METALJAX_STACKED_RELAYOUT_MB` | `2048` | user knob | plugin-native only: cap on the device memory one executable's relaid stacks may hold in total (row 10: 218 MB); a stack past the cap stays sliced, 0 disables the form |
| `METALJAX_STACKED_PACK` | `auto` | user knob | plugin-native only: the stacked SIBLING pack (`metal_stacked.cc`, row 10 rewrite 3): several stacked dots in one block that read the SAME activation against the same layer index and DIFFERENT per-layer stacks (row 10's q + kv_a over the attention norm; its router + the two shared-expert gates over the MLP norm) become ONE `gather_mm` over the stacks' [L, K, N] views concatenated on the free axis, materialized once per executable out of the RELAYOUT's budget (`METALJAX_STACKED_RELAYOUT_MB`, governor-admitted) with per-member last-axis slice VIEWS. `0` declines every group (the members keep their own dots); unset/`1`/`auto` = `metal_proj.cc`'s policy verbatim (in a group of >= 3 with one member at least twice as wide as the next, the wide one is left alone when the rest, packed, stay in their own gemv tile); `all` packs every member of every group. Decode-only (M == 1, the relayout's rule); a RELAID member never joins a group (its own pack is built first and packing it again would hold the stack twice), a per-layer matrix over 64 MiB is not a member (bandwidth-bound already), and the same stack twice in one group is refused. Bit-identical to the member dots: the pack is their own [L, K, N] layout with a larger N, and a `gemv_t`'s per-output K order does not depend on N below K = 8192 (verified bit-exact by `execute_test.py`'s `_p46_stacked_pack` and by stream identity on row 10). Every decision narrated under METALJAX_DEBUG=1 (`stacked:` lines) |
| `METALJAX_MEM_BUDGET_MB` | `3/4 of RAM` | user knob | plugin-native only: the memory governor's hard line on THIS PROCESS's footprint; past it a transfer or a program is refused with RESOURCE_EXHAUSTED |
| `METALJAX_MEM_FREE_FLOOR_MB` | `1/16 of RAM` | user knob | plugin-native only: the governor's SOFT line — the machine free list below which a load is paced and the page cache swept (a quarter of it is where MLX's pool is given back) |
| `METALJAX_MEM_FREE_SYSCTLS` | unset | user knob | plugin-native only: comma-separated sysctl names that replace the governor's built-in list of free-page counters (`vm.page_free_count` alone through macOS 26; plus the per-CPU and, on memory-tagging hardware, the tag-storage counters from macOS 27): the way out on a kernel that splits its free list differently (notes/no-panic-governor.md section 2.2) |
| `METALJAX_MEM_GOVERNOR` | `1` | user knob | plugin-native only: =0 turns the memory governor (and its page-cache discipline) off entirely |
| `METALJAX_MEM_SAMPLE_US` | `20000` | user knob | plugin-native only: how often the governor may re-read the machine; the fast path is a compare |
| `METALJAX_MEM_STALL_MS` | `5000` | user knob | plugin-native only: how long the governor waits at a hard line before refusing |
| `METALJAX_MEM_SYS_MB` | `3/4 of RAM` | user knob | plugin-native only: the governor's hard line on the MACHINE's unreclaimable memory (wired+anonymous+compressor) |
| `METALJAX_MEM_THROTTLE_KBPS` | `1048576` | user knob | plugin-native only: cumulative transfer rate a load is paced to while the free list is below the floor (1 GB/s) |
| `METALJAX_LOOP_CLEAR_COST` | `500000` | user knob | cache-clear cadence in loop op-units (default 500000) |
| `METALJAX_LOOP_SPECIALIZE` | `1` | user knob | plugin-native only: =0 replays the single generic body; on (default) compiles a counted loop's body ONCE PER CHUNK with the loop position folded into its dynamic slice/update starts (P49). The per-layer stack reads become `shared_buffer_slice` views (no `compute_dynamic_offset` kernel, no row copy) and the stacked-accumulator writes lose their offset kernel while keeping the same donation test and window copy -- bit-identical, and measured -49 % dispatches on the `_p49` synthetic. Costs one `mx::compile` trace per chunk on the first execute. On by default since 2026-09-21 (row 10 -1.2 ms/tok, rows 11/14 flat, texmo gate 106/106 in this mode). |
| `METALJAX_LOOP_SPECIALIZE_MAX` | `32` | user knob | plugin-native only: most position-specialised body variants one loop may build (`trip/K + trip%K`). Past it the loop declines and replays the single generic body; 0 disables the rewrite for every loop. |
| `METALJAX_MATMUL_PRECISION` | `high` | user knob | plugin-native: which MLX kernels the M5's f32 GEMM/attention/quantized matmul may use. `high` (unset) = native arch with `MLX_ENABLE_TF32=0` -- f32 stays off the neural accelerators (~1e-6 vs f64, the pinned class; bit-identical to `highest` on 9 of 10 swept shapes, 3.01e-6 vs 3.11e-6 on the tenth), bf16/f16 and quantized matmuls use them (row 16 86.8→42 ms, row 18 338→194 ms/step); `highest` = the pre-T1 whole-arch pin `MLX_METAL_GPU_ARCH=applegpu_g16g` (no accelerator kernels for ANY dtype, small-device GEMM tiles); `default` = MLX's own default (accelerator f32 at ~8e-4). Any other value is treated as `high`. |
| `METALJAX_MEMDBG` | `` | debug-bisect | =1 logs active/cache memory at loop clears and execute end |
| `METALJAX_MOE` | `1` | debug-bisect | =0 disables the expert-gather rewrite (Stage 1 and plugin-native) |
| `METALJAX_MOE_VERIFY` | `1` | debug-bisect | =0 skips the router check the expert gather rests on -- a misread axis is then SILENT |
| `METALJAX_MOE_VERIFY_DRAWS` | `3` | user knob | synthetic-logit draws per router check |
| `METALJAX_MSL` | `1` | debug-bisect | =0 disables msl_scan kernel codegen |
| `METALJAX_MSL_COOP_CAP` | `2200000` | user knob | coop dot work cap in elems/step (default 2.2M) |
| `METALJAX_MSL_COOP_MIN_F` | `8` | user knob | min state width for the coop preference (default 8) |
| `METALJAX_MSL_COOP_PREF` | `1` | user knob | =0 restores the pre-0.4.3 vector-over-coop mode pick |
| `METALJAX_MSL_INLANE` | `1` | user knob | =0 disables the in-lane small-dot rewrite (matrix-state cells) |
| `METALJAX_MSL_PACK_TRIGGER` | `30` | user knob | bindings above which kernel inputs pool per dtype (default 30) |
| `METALJAX_MSL_REG` | `16` | user knob | vector-mode register width cap (default 16) |
| `METALJAX_MLX_COMPILE_MODE` | `None` | debug-bisect | plugin-native only: MLX's own compiler mode (`no_fuse`/`no_simplify`/`disabled`), which has no MLX env var; attributes a compiled-vs-eager divergence to MLX's fusion |
| `METALJAX_MSL_VOLATILE` | `t` | workaround-retest | Metal compiler loop miscompile workaround; t=default, tmap/tv/load/0 to retest on OS updates |
| `METALJAX_MSL_WNORM` | `1` | user knob | =0 keeps source weight layouts (skips coalescing materialization) |
| `METALJAX_PLUGIN_PATH` | `None` | user knob | override the plugin dylib location |
| `METALJAX_QMM` | `1` | debug-bisect | =0 disables the quantized-matmul rewrite (Stage 1 and plugin-native) |
| `METALJAX_QMM_BATCH` | `1` | debug-bisect | =0 rejects dots that carry batching dims (a stack of per-expert weights) |
| `METALJAX_QMM_SCALES` | `auto` | user knob | pack scale/bias width: auto keeps the source when lossless, `source` always narrows, `f32` never does |
| `METALJAX_PROJ_PACK` | `auto` | user knob | plugin-native only: the projection PACK (`metal_proj.cc`, B6): sibling decode-step `dot_general`s over one activation with distinct loop-invariant weights become ONE dot over the weights concatenated along the output axis, packed once per executable (governor-admitted, keyed by the weights' identity like a stacked relayout) with per-consumer slice VIEWS. `0` declines every group; unset/`1`/`auto`: in a group of >= 3 with one member at least twice as wide as the next (q beside k and v) the wide one is left alone when the rest, packed, stay in their own gemv tile (gpt-oss 512+512 = 1024 keeps `bn4`: K+V, bit-identical, same PSO) and packed too when they would cross into a wider tile (Qwen3-0.6B 1024+1024 = 2048 is `bn16`: Q+K+V at 4096 shares q's tile) -- the tile rule is MLX's own `bn` steps at N >= 512 / 2048 (matmul.cpp 1099-1106); `kv` always leaves the wide member alone; `all` packs every eligible member (Q+K+V; k/v move to the wider PSO, expected identical, contract reports the bits). The pack's layout follows the weights' storage per group ([K, N] weights pack row-major [K, n_total] = `gemv_t`; [N, K] weights, `x @ W.T`, pack [n_total, K] = the non-T `gemv`; either way the members' own kernel). Decode-only (M == 1); members over 64 MiB, donated weights, weights the program UPDATES (a result of the weight's type derived from it, a training step), batching dims and middle-contracted (batched-arm) weights decline with the reason narrated under METALJAX_DEBUG=1 (`proj:` lines). A pack is keyed by its weights' identity: fresh weights repack twice (`kMaxProjRepacks`), then the executable re-lowers WITHOUT the projection packs and keeps every other recognizer (narrated `re-lowering without them`) |
| `METALJAX_PROJ_PACK_MB` | `2048` | user knob | plugin-native only: cap on the device memory one executable's projection packs may hold in total (row 7 K+V: 142 MB; Q+K+V: 708 MB); packs are built smallest first and one past the cap declines (its dots run as written), 0 disables the form |
| `METALJAX_PROJ_PACK_LAYOUT` | `` | debug-bisect | plugin-native only: unset = each group packs in its weights' own storage order (bit-identical to the members' dots); `=nk` / `=kn` force every pack to the row-major [n_total, K] (contracted on dim 1, MLX reads it transposed: the non-T `gemv`, 22 serial K steps instead of 90 on a [2880 -> 1024] bf16 pack, no in-loop barrier) / [K, n_total] (`gemv_t`) layout regardless of storage -- the A/B arm for the OTHER kernel, NOT bit-identical to the literal dots on the groups it flips (a different reduction order) |
| `METALJAX_ROPE_VIEW` | `1` | debug-bisect | plugin-native only: =0 turns off the rotate-half rope rewrite (`metal_rope.cc`: `x*cos + concat(-x2, x1)*sin` lowered as one fused kernel over a stride -1 view of x, the sign folded onto the table -- bit-exact, three dispatches fewer per apply); the literal tape is the A/B arm |
| `METALJAX_RECOGNIZE` | `1` | debug-bisect | plugin-native only: =0 turns off ALL THREE recognizer emits, i.e. the second (fused) lowering is never built -- the control for what an emit is worth |
| `METALJAX_SDPA` | `1` | debug-bisect | =0 disables the fused-attention rewrite (Stage 1 and plugin-native) |
| `METALJAX_SYNC` | `0` | debug-bisect | (see src/metaljax/engine.py) |
| `METALJAX_TRACE_BUDGET` | `20000` | user knob | max ops in one mx.compile trace (default 20000) |
| `METALJAX_WHILE_PIPELINE` | `1` | debug-bisect | =0 restores the serial (two-round-trip) dynamic while on the native engine. A dynamic while pipelines when its body COMPILES (one graph call to speculate) whatever its tape size; an EAGER body pipelines only up to 256 entries, and a value >1 replaces that eager threshold |
| `METALJAX_WHILE_SUBMIT_AHEAD` | `1` | debug-bisect | plugin-native: =0 makes a pipelined dynamic while READ iteration t's condition before it submits t+1 (the 0.11.6 shape). Default: from the third iteration on, t+1 is submitted first and dropped if the loop stops; the loop holds its carry across the submission, so a speculative step copies the KV cache root once (`slice_update_copied` +1/step) instead of writing in place, and the governor is asked (without stalling) whether one more in-flight step fits. Narrated as `while(pipelined+ahead): ... ahead_steps= ahead_declined= ahead_failures= ahead_copy_mb= ahead_inflight_mb=` |
| `METALJAX_WHILE_AHEAD_COPY_MB` | `128` | user knob | plugin-native: the most a submit-ahead step may have to copy per iteration (the bytes of the carries the body does not pass through unchanged, which bounds the ones it updates in place). Above the cap the loop reads first: past ~128 MB the copy costs more device time than the bubble it hides |
| `MJDBG_NODSIZE` | `None` | debug-bisect | narrow vector-mode dot cap for bisection |
| `MJDBG_NOHOIST` | `None` | debug-bisect | (see src/metaljax/msl_scan.py) |
| `MJDBG_NONESTED` | `None` | debug-bisect | (see src/metaljax/msl_scan.py) |
| `MJDBG_NOREDREG` | `None` | debug-bisect | disable in-lane register reduces for bisection |
| `METALJAX_VERIFY_COMPILE` | `None` | debug-bisect | plugin-native only: =1 runs every executable a second time op by op and reports outputs that differ from the compiled path; =dump also prints the arguments and both answers |
| `MJDBG_VERIFY_MSL` | `None` | debug-bisect | verify every msl plan against the raw loop; dumps mismatches |

METALJAX_MATMUL_PRECISION is the switch between exact f32 and the neural
accelerators' f32 path; `MLX_*` variables are implementation details of the
current engine, not a supported interface (Oleg, 2026-11-30).  The precision
pair is set from the mode before MLX builds its Metal device -- by the loader
(`src/jax_plugins/metal/__init__.py` `_apply_matmul_precision`) and again by
the plugin's static initializer (`plugin-native/metal/metal_client.cc`
`ApplyMatmulPrecision`, for C++ embedders):
`high` (default, and any unrecognised value) sets `MLX_ENABLE_TF32=0`
OVERRIDING an exported value; `highest` sets `MLX_METAL_GPU_ARCH=applegpu_g16g`
and `MLX_ENABLE_TF32=0`, both overriding; `default` sets `MLX_ENABLE_TF32=1`
only if nothing was exported (MLX's own behaviour honours the export).  An
exported value that disagrees with the mode is reported once per process
(Python `logging` WARNING from the loader; stderr from the plugin when no
loader ran), naming the variable, the mode and the remedy.
The override is process-wide: any other MLX loaded into the same process
(a pip `mlx` imported later) sees the same values.
`METALJAX_PRECISION_APPLIED` (internal, "<pid>:K=V,...", the two precision
variables only) records what METALJAX wrote -- in this process, plus an
ancestor's entries whose value is unchanged -- never a user's export, so
metaljax never warns about a value it set itself.  Nothing is erased: an
inherited value counts as the process's own.  When that keeps a child
STRICTER than its own mode -- a `default` child of a `high` / `highest`
parent keeps MLX_ENABLE_TF32=0 (f32 stays off the accelerators, slower than
MLX's default), or a `high` / `default` child of a `highest` parent keeps
MLX_METAL_GPU_ARCH=applegpu_g16g (bf16 / f16 / quantized matmuls also off
the accelerators) -- metaljax says so once (a WARNING-level note naming the
variable, where it came from, the cost and the remedy: unset that variable
in the child's environment).
The command-buffer budgets `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER`
(and the fork's `MLX_MAX_MB_TRANSIENT_ONLY`) are still set only as defaults
(`setenv` overwrite=0 / `os.environ.setdefault`): an exported value wins, as
tests and A/B probes rely on.
