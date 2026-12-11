# Known limitations

Three platform constraints are permanent (detailed in [coverage and
known gaps](coverage.md)): no float64 or complex128 (programs that use them
fail at compile time), one physical device
(single-device `pmap`/`shard_map`/collectives work; real multi-device
sharding has no hardware), and denormals flushing to zero on the GPU.

Performance and operational, not correctness:

- **Serialized executables are programs, not binaries.**
  `jax.experimental.serialize_executable` stores the program (its StableHLO),
  its compile options and its boundary; loading one compiles it again, in
  the build of metaljax that wrote it only, and saves no time. Programs
  with host callbacks (`pure_callback`, `io_callback`, `jax.debug.*`) are
  refused at serialize and at load. For the same reason jax's persistent
  compilation cache (`jax_compilation_cache_dir`) keeps Metal programs out
  (a hit would compile again); CPU programs in the same process are cached
  as usual when CPU compiled first. The compile options stored
  (`compiler_options` and layouts) are capped by the program: 64 KiB plus
  a small allowance per argument and result, 1 MiB at most; an executable
  compiled with more cannot be serialized, and the refusal names the
  limit. A loaded executable computes under the `METALJAX_*` settings of
  the process that loads it (the matmul precision mode, for one), not of
  the process that saved it. A serialized blob is checked for damage
  (a CRC), not authenticated: loading one compiles whatever program it
  holds, so load only blobs you would compile yourself.

- **Decode trails the dedicated Metal inference stacks** by 1.1–1.9× on
  the [model table](benchmarks.md#real-models) (row 10 by 4.0× in this release, see
  [*Known costs in 0.12.0*](../CHANGELOG.md#0120)); **prefill and model load trail by more** (about 5× and
  20–30× when last measured, 2026-08; not re-measured for 0.12.0). Decode
  is the optimized path.
- **The memory governor can refuse work that would still fit.** It is
  there so that a program that outgrows the machine gets a clean
  `RESOURCE_EXHAUSTED` instead of freezing macOS: as memory runs short it
  paces host → device transfers, drops the page cache a load leaves
  behind and trims the plugin's buffer caches, then waits up to 5 s at a
  hard line, and refuses only if that is not enough. Its hard lines are ¾
  of RAM for this process's footprint (`METALJAX_MEM_BUDGET_MB`) and ¾ of
  RAM for everything the machine has claimed, wired, anonymous and
  compressed, whoever holds it (`METALJAX_MEM_SYS_MB`).
  Because the second line counts other applications, memory that could
  still be paged out, and the freed blocks the system allocator keeps
  cached (next item), the governor can refuse a load that would have
  fitted, or that would merely have run slowly: in a synthetic test on
  macOS 27.2.1 it refused at 57 GiB of live GPU buffers with 24 GiB
  free, 25 GiB of the memory it counted being the allocator's stale
  cache. Raise the two lines, or set `METALJAX_MEM_GOVERNOR=0` to turn
  the governor off (and lose its protection). Large checkpoint restores
  can need the machine line raised: row 10 (DeepSeek-V2-Lite) runs at
  `METALJAX_MEM_SYS_MB=107520` on a 128 GB machine; under the default the
  governor refuses it cleanly and the run does not start.
  `METALJAX_MEM_FREE_SYSCTLS` replaces the kernel counters it reads for
  free memory (see [the 0.12.0 changelog](../CHANGELOG.md#0120)). The memory management is
  being reworked to refuse as rarely as possible. Details:
  [`notes/no-panic-governor.md`](../notes/no-panic-governor.md).
- **macOS's allocator keeps the large blocks a model loader frees.** A
  checkpoint loader typically reads each tensor into a host array,
  converts it, hands it to `jax.device_put` and drops it. macOS's
  allocator caches freed large blocks inside the process, where they
  count as the process's memory, for the system and for the governor. On
  macOS 26.6.2 they stayed while the model decoded (46–47 GiB on the
  MaxText rows 10 and 15); on macOS 27.2.1 the system takes them back by
  itself, in three batches about 13–18, 25–30 and 37–42 s after the free
  (46 GiB in a synthetic test). Setting `MallocLargeCache=0` in the
  environment when the process starts turns that cache off. Measured on
  macOS 26.6.2: row 15 then held 18 GiB after its load (its parameters
  are 15.3 GiB) instead of 62–64 GiB, and peaked at 50–52 instead of
  74–76 GiB; row 10 held 30–31 GiB instead of 77–78 while it decoded, and
  peaked at 78 instead of 93 GiB. Not measured on macOS 27.
- **macOS 27.2.1 froze twice in our synthetic tests right after a process
  freed tens of GiB of large malloc blocks at once.** In about 32 runs
  that freed 46 GiB of 1 GiB blocks, the machine stopped responding twice
  and restarted on a kernel watchdog panic: once about 13 s after the
  free, in a run that then filled GPU buffers through the plugin with the
  memory governor off, and once at the free itself, in plain Python and
  NumPy with no GPU and no plugin. 18–66 GiB of memory were free at the
  time, so neither was an out-of-memory. Model loaders free host memory
  in this way; the release gate's big model rows, whose loaders free tens
  of GiB, did not meet it. Whether `MallocLargeCache=0` avoids it is not
  known.
- **A big quantized model pays a one-time pack wave.** Row 20
  (Qwen3-235B-A22B 3-bit), last run at 0.11.8, spent ~58 minutes packing
  quantized weights at a ~103 GB peak before steady decode (45.2 ms/token
  at the 0.11.8 gate). The pack is once per process, not per step.
- **keras-hub's Gemma4 int4/int8 quantization is broken upstream** (still
  present as of 2026-09-19): the decoder block's "HOTFIX" multiplies by
  unscaled codes, producing a numerically broken model on *every*
  backend. Our benchmark harness works around it
  (`scripts/model_bench/int4_fix.py`); a user's own quantized Gemma4 will
  be wrong until keras-hub fixes it.
- **Scan bodies that don't fit the kernel-codegen patterns** (gather/
  scatter in the loop, non-affine indexing, bodies exceeding the trace or
  binding budgets) fall back to per-timestep compiled-graph replay, which
  pays per-step dispatch.
- **Buffer donation is honoured** (`donate_argnums` invalidates the
  donated inputs, matching other backends), but MLX cannot write outputs
  into the donated memory in place — the win is prompt buffer release
  rather than CUDA-style aliasing.
