# Environment variables

The knobs worth knowing. More flags, including the recognizer A/B
switches and the debug-only ones, are described with their categories in
[`notes/env-flags.md`](../notes/env-flags.md) (that list predates 0.12.0 and
is not complete).

| Variable | Default | Meaning |
|---|---|---|
| `JAX_PLATFORMS` | *(unset)* | Set to `metal,cpu` (or `metal`) to select the backend; unset keeps CPU default. Host callbacks need `cpu` listed. |
| `METALJAX_PLUGIN_PATH` | *(auto)* | Override the path to `libmetal_pjrt_native.dylib` — how a measurement pins one specific build. |
| `METALJAX_MATMUL_PRECISION` | `high` | THE switch between exact f32 and the neural accelerators' f32 path, for GEMM / attention / quantized matmul. `high`: f32 stays off the neural accelerators (exact, ~1e-6 vs f64) while bf16/f16 and quantized matmuls use them. `highest`: the pre-accelerator arch pin, no accelerator kernels for any dtype. `default`: MLX's own behaviour (accelerator f32, ~8e-4; faster). MLX's own variables (`MLX_ENABLE_TF32`, `MLX_METAL_GPU_ARCH`, ...) are implementation details of the current engine, not a supported interface: under `high` and `highest` an exported value that disagrees is overridden, with one warning naming it. |
| `METALJAX_MEM_GOVERNOR` | `1` | The memory governor: under host-memory pressure the plugin paces ingest, sweeps the page cache and trims its buffer pool rather than letting the machine wire itself to death, and raises a clean `RESOURCE_EXHAUSTED` if that is not enough. `0` disables it. |
| `METALJAX_MEM_BUDGET_MB` | ¾ of RAM | The governor's hard line on **this process's** footprint; past it a transfer or a program is refused. |
| `METALJAX_MEM_SYS_MB` | ¾ of RAM | The governor's hard line on the **machine's** unreclaimable memory (wired + anonymous + compressor). Big checkpoint restores may need this raised (see [known limitations](limitations.md)). |
| `METALJAX_MEM_FREE_FLOOR_MB` | 1/16 of RAM | The soft line: the free list below which a load is paced and the page cache swept. |
| `METALJAX_MEM_FREE_SYSCTLS` | *(unset)* | Comma-separated sysctl names that replace the governor's built-in list of free-page counters (`vm.page_free_count` alone through macOS 26; from macOS 27 also the per-CPU free queues and, on chips with memory tagging, the free tag-storage counters). For a kernel that splits its free count differently. |
| `METALJAX_STAGE_POOL_MB` | `4096` | How much the host-transfer staging pool may keep of blocks whose arrays have died, for reuse by the next transfer. `0` turns the pool off (staging from malloc, as before 0.12.0). |
| `METALJAX_COMPILE_BYTES_MB` | `65536` | Memory ceiling on a single fused trace (the op-count budget is `METALJAX_TRACE_BUDGET`). Over it, the program / while body / unrolled loop / chunked replay runs op by op instead. `0` disables the gate. |
| `METALJAX_TRACE_BUDGET` | `20000` | Max ops in one fused trace. |
| `METALJAX_EAGER_FLUSH_MB` | `1024` | Safety net for programs that run op by op: after this much estimated result data with no sync point, the engine settles what is live so the pending graph stays bounded. `0` disables it. |
| `METALJAX_INGEST_CLEAR_MB` | `8192` | Reclamation cadence of the host→device transfer path, in megabytes ingested — a model load reaches no other sync point. `0` disables it. |
| `METALJAX_CHUNK_MAX` | `16` | Max loop iterations replayed per compiled chunk. |
| `METALJAX_LOOP_INFLIGHT_MB` | `1024` | How many bytes of submitted-but-unfinished loop iterations may be in flight before the host waits for the oldest. Bounds the memory of training loops whose host side runs ahead of the GPU; `0` restores the op-count cadence alone. |
| `METALJAX_LOOP_SPECIALIZE` | `1` | Compile a counted loop's body once per chunk with the loop position folded into its dynamic slice starts (bit-identical, fewer dispatches). `0` replays one generic body. |
| `METALJAX_PROJ_PACK` | `auto` | Sibling decode projections over one activation packed into one dot over concatenated weights (`_MB` caps the device memory the packs may hold). `0` declines every group, `all` packs every eligible member. |
| `METALJAX_STACKED_PACK` | `auto` | The same for stacked per-layer dots reading one activation: one `gather_mm` over their concatenated views (`METALJAX_STACKED_RELAYOUT_MB` caps it). `0` declines, `all` packs everything. |
| `METALJAX_QMM_SCALES` | `auto` | Width of a quantized matmul's repacked scale/bias tables. `auto` keeps the model's own width when the folded bias is exactly representable and widens to f32 otherwise; `source` always keeps the narrow width; `f32` never narrows. |
| `METALJAX_QMM` / `_SDPA` / `_MOE` / `_ROPE_VIEW` / `_KV_INPLACE` / `_RECOGNIZE` | `1` | Recognizer switches: `0` runs the literal graph instead of the fused form (`_RECOGNIZE=0` turns off all of them). Diagnostic A/B arms — the fused forms are the measured path. |
| `METALJAX_DEBUG` | *(unset)* | `1` narrates every compile, loop, pack and recognizer decision on stderr. |
