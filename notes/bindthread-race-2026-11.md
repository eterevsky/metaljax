# BindThread race: a thread's first entry against a running evaluation (2026-11)

Logs, probes and every number below: `~/.cache/metaljax-bench/logs/jax0120/bindrace/`
(`results/*.jsonl`, `results/regtests.txt`, `step*.log`, `validate/`).

## What happened

Two segfaults on 2026-11-12 with the same stack, `EXC_BAD_ACCESS` in
`mlx::core::metal::get_command_encoder(Stream)+376` <- `gpu::eval` <- `eval_impl` <-
`mx::eval` <- `EvalRecovering` <- `MetalLoadedExecutable::RunOnce`:

- `python3.14-2026-11-12-130746.ips`: `execute_test.py`, "32 executes on 8 threads"
  (a `ThreadPoolExecutor(8)`). Fault address 0x6c5b11. When it crashed, pool thread 0_1
  was inside `BindThread` -> `mx::new_thread_unsafe_stream` -> `CommandEncoder::CommandEncoder`
  (creating its Metal command queue inside `try_emplace`), and five more pool threads were
  waiting on MLX's `all_streams()` mutex inside `BindThread`.
- `python3.14-2026-11-12-115128.ips`: `tests/test_gc_hook.py::
  test_a_recovery_inside_its_own_collection_beside_another_waiter[8]` (its multi-threaded
  child). Fault address 0x400.

## The race

Every PJRT entry point starts with `BindThread(); SubmissionGuard s = SubmissionLock();`.
`BindThread`'s once-per-thread initializer called `mx::new_thread_unsafe_stream`, which
does `get_global_command_encoders().try_emplace(...)` on a plain static
`std::unordered_map<int, CommandEncoder>` (vendored MLX: `mlx/stream.cpp`,
`backend/metal/eval.cpp`). The only guard is MLX's `all_streams()` mutex, which no reader
takes. Every primitive an evaluation encodes calls `metal::get_command_encoder(Stream)`:
a `find()` in the thread-local map, then in that global map, with no lock of MLX's own.
The submission lock serialized evaluations against each other, but the insert ran BEFORE
the lock was taken, so a thread arriving for the first time could insert (and rehash)
while a thread inside the lock was in `find()`.

Two outcomes, both measured below:

- the lookup reads a bucket array a rehash has just freed, or a half-relinked node: a
  segfault in `get_command_encoder`;
- the lookup walks a chain the insert is relinking and stops early: a MISS. MLX then
  throws `There is no Stream(gpu, N) in current thread.`, which the plugin reports as
  `INTERNAL: metaljax-native: <program> failed: There is no Stream(gpu, N) in current
  thread.` In libc++ even an insert without a rehash can do this: inserting into an
  empty bucket relinks the node at the head of the list, and a reader that already
  loaded the old bucket pointer sees the new node (another bucket) next and ends its walk.

**So yes: this race produces the "There is no Stream(gpu, 1)" INTERNAL.** In the Python
probe on the unfixed plugin, 55 of 60 trials failed with exactly
`INTERNAL: metaljax-native: jit_chain failed: There is no Stream(gpu, N) in current
thread.` (N = 1: 22, 2: 16, 3: 15, 4: 2 -- the evaluating threads' streams; the main
thread binds stream 0), and the native stress test's misses are all
`There is no Stream(gpu, 1)` (its evaluator's stream). It is not necessarily the only
source of that message: a lazy array built on a thread-LOCAL stream (a thread whose first
MLX work was a compile, which does not bind) and evaluated on another thread gives the
same text, and tests/test_concurrency.py documents an earlier case of that kind.

The older comment in `metal_stream.h` ("eight genuinely concurrent evals segfault inside
metal::get_command_encoder ~5% of runs") described the same crash before the submission
lock existed. Concurrent `find()`s on an unchanging map are safe, so that crash was very
likely this insert-versus-lookup race in a more exposed form (eight pool threads binding
while seven others evaluated); the lock made it rarer by serializing the readers, not
impossible. That is an inference, not a measurement.

## The fix

1. `BindThread`'s initializer takes the submission lock around `new_thread_unsafe_stream`
   and `set_default_stream` (`metal/metal_stream.cc`). After the first call the per-call
   path is unchanged: a test of the `thread_local` guard.
2. `CompileAndLoad` holds the submission lock around each `LowerModule` call
   (`metal/metal_client.cc`). The lowering evaluates (the constant fold, payloads settled to
   leaves, kernel probes), and on a thread bound earlier those evaluations look their
   stream up in the same global map -- the second unlocked path of the same kind, listed in
   notes/gap-vs-jax-0.12.0.1-2026-11-11.md 4.3 ("MLX evaluated during compile without the
   submission lock"). Only around the lowering: the collection point after a failed
   lowering must hold no plugin lock, so each lowering takes the lock and gives it back.

The two new tests exercise the first change only: both fail on BEFORE, which lacks both
changes, and no arm with only the first was built, so reverting the compile lock alone
would pass them. The second change rests on reading the code (with `BindThread` locked and
the lowering not, a lowering on a bound thread still looks its stream up unlocked against
a locked insert) and on the review's mixed probe (`review1/dl_child.py`: about 1,600
compiles per trial on bound threads beside fresh first entries, callbacks and collections,
20 of 20 clean on FIX, 6 of 6 failing on BEFORE).

What the compile lock costs: in a multi-threaded process, other threads' executes and
host transfers wait while a lowering runs (seconds for a large model); a single-threaded
process sees no change. Not measured. The alternative, locks around each evaluation
inside the lowering, is harder to prove complete.

Not taken (review suggestion): calling `BindThread()` in `CompileAndLoad`, so that a
compiling thread that was never bound gets a stream in the global map instead of a
thread-local one. It would close the other possible source of "There is no Stream(gpu,
N)" (a lazy array built on such a thread and evaluated on another; no known trigger --
the lowering settles its payloads to leaves), at the price of a permanent stream for
every thread that only ever compiles. Revisit if that form is ever seen.

Why neither can deadlock:

- **Recursion.** The lock is recursive; a thread that somehow holds it at its first
  `BindThread`, or a lowering whose `retire_after_throw(lock=true)` takes it again, only
  deepens it.
- **Same waits as before.** Every `BindThread` call site takes `SubmissionLock()` on the
  very next line, holding exactly what it held a line earlier. Taking the lock inside
  `BindThread` therefore adds no wait state that did not already exist: any deadlock
  through the new acquisition would already exist through the old one.
- **The yield protocol.** Nothing inside the new critical sections yields or waits for a
  plugin lock. A thread paused in a host callback (lock released by `release_all`) is
  already bound; fresh threads its Python starts take the free lock. A compile nested in a
  callback holds the calling run's `lock_` and takes the submission lock -- exactly the
  state of an execute nested there, which the protocol already handles (a holder waiting
  for that `lock_` yields the submission lock while it waits). Collection points
  (`gc_collect_round`) yield the lock, are off inside a lowering (`GcCollectPoints`
  defaults off; the callback trampoline turns them off), and the compile's own retry
  round runs after the lowering has released the lock.
- **The GIL.** The new critical sections never take it. A thread that holds the GIL and
  waits for the lock (jaxlib keeps it through the PJRT read of `np.asarray`) was already
  possible; whoever holds the lock never needs the GIL without yielding first (that is the
  yield protocol's invariant). jaxlib releases the GIL around `CompileAndLoad`.
- **MLX's `all_streams()` mutex** is taken inside the new critical section (by
  `new_thread_unsafe_stream`, and by `new_stream` when an unbound compiling thread gets
  its default stream). It is a leaf: MLX holds it only while it builds a stream and a
  command queue, never while waiting for anything of the plugin's. Lock order is always
  submission -> all_streams.
- Lock order against the plugin's other mutexes is unchanged: the kernel-probe build
  mutexes (gdn, mla, ops_elementwise, qmm) are taken inside the submission lock by the
  lowering as by an execute; `fuse_mu_` and program `lock_`s are not taken by a lowering
  (the fold's temporary program is private).

`METALJAX_CONCURRENT_EXECUTE=1` (no lock at all) stays documented-unsafe, now for this
reason too.

## Measured rates

All on BEFORE = frozen-j012-merge14-c158dd84.dylib (main 27a8ea6) versus FIX =
frozen-j012-bindrace-FIX1-69d44675.dylib (the final build is byte-identical; the later
edits were comments only).

| probe | BEFORE | FIX |
|---|---|---|
| `metal/bindthread_race_test` (1,200 fresh threads, waves of 8, one evaluator under the lock) | 17/30 failed: 13 misses ("There is no Stream(gpu, 1)"), 4 segfaults in `get_command_encoder+376` | 0/60 and 0/50 failed |
| Python probe (`probe_child.py 1200 16 3`: 3 evaluating threads, 1,200 fresh threads in waves of 16 doing a device_put, a jit call on a host array or a host read) | 59/60 failed: 55 INTERNAL "There is no Stream(gpu, N)", 4 segfaults in `get_command_encoder` | 0/60 failed |
| Python probe, 256 fresh threads (calibration) | 0/2 failed | -- |
| `tests/test_concurrency.py::test_first_entries_beside_running_executes` (same shape as the probe, 1,200 fresh threads) | 20/20 failed | 0/50 failed |

No wrong values and no hangs in any trial. Files: `results/rates-cc.jsonl`,
`results/rates-py.jsonl`, `results/cal-*.jsonl`, `results/regtests.txt`,
`results/pytest-BEFORE-full-*.log`; every segfault's `.ips` is named in its jsonl line.

## Thread churn (measured, not changed)

MLX never removes a thread-unsafe stream: every thread ever bound keeps a stream, a
`CommandEncoder` and an `MTLCommandQueue` for the life of the process. `churn_child.py`
runs N short-lived threads one after another, each doing one tiny jitted execute and
reading the result (`results/churn.jsonl`):

| | 2,000 threads | 10,000 threads |
|---|---|---|
| survived | BEFORE yes, FIX yes | BEFORE yes, FIX yes |
| RSS (start 276 MB) | 475 MB both | 1,276 MB both |
| RSS per bound thread | ~100 KB, linear | ~100 KB, linear |
| time per thread (create, bind, execute, read, join) | 0.32-0.36 ms, flat | 0.32-0.43 ms per 250-thread window, no trend |
| process exit after the last line | 0.75 s / 0.65 s | 3.15 s / 4.07 s |

No count up to 10,000 made stream or command-queue creation fail. If it did, MLX throws
`[metal::CommandEncoder] Failed to make new command queue.` from `BindThread` (not
observed). The exit time is MLX's static map destroying every encoder (each
`~CommandEncoder` synchronizes its queue), about 0.3-0.4 ms per stream; the exit times
are one run per arm, and the teardown runs unlocked on both, so the 0.9 s between the
arms at 10,000 threads is not a measured difference. Not tested past
10,000: each command queue is a kernel object, and this machine has a history of kernel
resources outliving a process.

## Steady-state cost

The per-call path is unchanged (a `thread_local` test). Paired measurement of a tiny
jitted call read back with `np.asarray` (`cost_child.py`, 10 alternating rounds, 5 BEFORE
first and 5 FIX first, median of five 2,000-call blocks each; `results/cost.jsonl`):
BEFORE 169.24 us, FIX 169.98 us (means of the round medians); paired differences
-2.53 .. +2.75 us, median +1.3 us (0.8 %). The spread within each arm is as large as the
difference, which is layout noise rather than anything on the call path.

## Audit: everything else that touches MLX streams, encoders or evaluation

Under the submission lock:

- Execute (`RunOnce` and everything beneath it: runtime programs, control flow, msl,
  compiled graphs, `EvalRecovering`, `CopyApart`, `LowerModuleFused` and the pack waves),
  except inside yielded stretches (host callbacks, waits for a busy program or `fuse_mu_`,
  collection rounds), where the yielding thread evaluates nothing itself.
- Host transfers in and out (`BufferFromHostBuffer`, `MetalBuffer::Settled`, `Relaid`,
  `Unlaid`, `Physical`, `InOrder`, the external-reference path, `CopyToMemorySpace`).
- The governor's `settle_device` (`mx::synchronize`) and every `mx::clear_cache` (allocator
  only, no encoder map) on those paths; `retire_after_throw(lock=true)`.
- NOW: a thread's first `BindThread`, and a compile's lowering.

Not under it, and why that is safe or left:

- **Thread exit.** A bound thread's thread-local encoder map is empty (its stream lives in
  the global map and is never removed), so thread exit does not touch the global map. A
  thread whose first MLX work was a compile has a thread-LOCAL stream (`mx::new_stream`,
  inserted into its own thread-local map); its encoder is destroyed at thread exit and
  touches only that map. MLX's compile cache is thread-local too
  (`static thread_local CompilerCache`, mlx/compile.cpp).
- **Collector threads** (runtime/host.cc) run Python finalizers. A finalizer that enters
  the plugin binds the collector thread through `BindThread` -- these are fresh threads,
  exactly the kind this race hit in test_gc_hook.py -- and is now locked. Buffers and
  arrays freed there release allocator memory only.
- **`MetalBuffer::Delete` / destructors, `Program::~Program`.** Array release (allocator)
  and `mx::detail::compile_erase` (MLX's thread-local compile cache): no encoder map.
  Side finding, left: `compile_erase` erases from the CALLING thread's cache only, so an
  executable destroyed on another thread than the one that ran it leaves its compiled
  graphs in that thread's cache until the thread exits. (On the v0.32.4 MLX port this is
  closed: `compile_erase` takes the cache to erase from, each compile cache has its own
  lock, and `Program::CompileCaches` (runtime/compile.cc) erases from every thread that
  called the variant. Its mutex is a leaf: held only around its own list and
  `compile_erase`'s map erase, never while the submission lock is taken or a trace runs.)
- **Metal completion handlers** (Metal's threads) call `scheduler::notify_task_completion`:
  counters, no map lookup.
- **Process exit.** MLX's global encoder map is a function-local static destroyed by the
  exit-time destructors, unlocked; a daemon thread still evaluating then reads a destroyed
  map -- the known "segfault at interpreter exit with daemon threads mid-execute" (gap
  note 4.3). Left; the exit time above is the same teardown.
- `mx::clear_streams()` (which clears the global map on the main thread) is never called by
  the plugin or the loader.

## Validation on FIX (frozen-j012-bindrace-FIX1-69d44675.dylib, `validate/`)

- `pytest tests/`: 4442 passed, 109 xfailed, 0 failed (main: 4441 / 109; the one more is
  the new test).
- `plugin-native/execute_test.py`, five runs: "all cases match the CPU backend" each time,
  "32 executes on 8 threads ok" each time.
- `tests/test_gc_hook.py`, five runs: 29 passed each time.
- `plugin-native/ingest_test.py`: 0 failed.
- `plugin-native/texmo_gate.py`: first run 105 ok, 1 FAIL on `db08-b4l1024` with
  `worst=inf sens=0 bad=19` -- the documented lottery row (notes/release-gates-0.11.5.md
  4c: fresh model and data per run, an `lrnn.4.4` recurrence over 1024 steps that can
  diverge; the same signature is in logs/jax0120/cumnan/round3/suites/texmo-cumnan.log).
  Re-run: 106 ok, 0 FAIL; `db08-b4l1024` alone five times on each arm: 10 of 10 ok.
- `bazel test //...`: 5 of 5 pass (the four existing tests and `bindthread_race_test`).
