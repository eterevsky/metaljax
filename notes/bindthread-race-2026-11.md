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

Not taken then (review suggestion): calling `BindThread()` in `CompileAndLoad`, so that a
compiling thread that was never bound gets a stream in the global map instead of a
thread-local one. It would close the other possible source of "There is no Stream(gpu,
N)" (a lazy array built on such a thread and evaluated on another; no known trigger --
the lowering settles its payloads to leaves), at the price of a permanent stream for
every thread that only ever compiles. TAKEN 2026-11-22, with the refused bind (below:
"A compile binds first").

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
`[metal::CommandEncoder] Failed to make new command queue.` -- which `BindThread` now
returns as RESOURCE_EXHAUSTED (next section; never observed for real, reached only
through a test interposer). The exit time is MLX's static map destroying every encoder (each
`~CommandEncoder` synchronizes its queue), about 0.3-0.4 ms per stream; the exit times
are one run per arm, and the teardown runs unlocked on both, so the 0.9 s between the
arms at 10,000 threads is not a measured difference. Not tested past
10,000: each command queue is a kernel object, and this machine has a history of kernel
resources outliving a process.

## A refused bind (2026-11-15)

Until 2026-11-15 `BindThread` returned void and made the stream inside a function-local
`thread_local` initializer: if MLX threw there, the exception left the entry point and
crossed the PJRT C API, which does not catch -- jax raised MLX's bare text as a
`RuntimeError` (a transfer, a host read) or a `ValueError` (a jit call), and another
embedder would `std::terminate`. Now `BindThread()` returns `absl::Status`, and every
entry point (`BufferFromHostBuffer`, `RunOnce`, the eight in `metal_buffer.cc`, and since
2026-11-22 `CompileAndLoad`) returns it before touching MLX:

- **Mapping**: `metal_attempt.h` `MlxStatus`, the byte exits' rule plus "Failed to make
  new command queue" -> RESOURCE_EXHAUSTED (the device refusing a kernel object, the
  same class as a refused newBuffer; since 2026-11-22 also "Failed to create Metal shared
  event", below); anything else INTERNAL. The text is
  `metaljax: binding the thread's MLX stream: <MLX's text>`.
- **No retire**: the mapping alone, not `MlxFailure`. No eval ran, so nothing is encoded;
  and `retire_after_throw`'s `mx::synchronize()` on a thread with no default stream
  makes MLX create one -- another queue asked of a machine that just refused one, plus a
  wait for every stream's command buffers.
- **Not sticky**: the thread stays unbound (`BoundStreamIndex()` -1) and its next entry
  tries again. A stream made whose `set_default_stream` then threw (not reached in
  practice: it throws without a GPU backend, or on a bad_alloc; not tested) is kept for that next try rather
  than made twice.
- **The transfer's callback**: `BufferFromHostBuffer` runs `on_done_with_host_buffer` on a
  refused bind, as on its other refusals by the machine (the governor, the staging
  malloc, MLX); its argument errors return without it, as before.
- **Cost**: the bound path is a `thread_local` test in an out-of-line function and a
  status check at the caller -- what the guarded initializer's test cost before, plus
  the check (paired A/B: logs/jax0120/putcatch/bind/ab/). On the v0.32.4 MLX, the whole
  change (both halves and the compile bind) against the build without it
  (frozen-j012-putcatch-C1-0d61b822 vs frozen-j012-merge17-665d0763, 10 paired rounds,
  fresh warmed processes; logs/jax0120/putcatch/rebase/ab/), median ratio of round
  pairs: exec_tiny 1.017 (remeasured over 16 more rounds: 1.000), read_small 1.006
  (0.996), put_small64 1.001, put_small4k 1.001, put_stream 256 MB 1.007,
  put_stream 16 MB 0.997, a 200-compile cell 1.002 (0.993). exec_tiny's first-battery
  arm medians (146.6 / 157.9 us) are a machine-level shift between rounds (both arms of
  a round at ~140 or at ~152-174 us), not a difference within a round.

What a refused bind leaves in MLX: `new_thread_unsafe_stream` appends the stream to MLX's
process-wide list (`all_streams()`, mlx/stream.cpp) before the encoder is made, and
`try_emplace` leaves the encoder map unchanged when the encoder's constructor throws. So
one list entry with no encoder behind it, per refusal, forever -- measured: 200 refused
first entries, 200 queues refused, the list 14 -> 214 (+200), and the next thread to bind
got index 214 (`bind_refused_test`). Indices are the list's size, so a dead index is
never reused and no live stream can collide with one. Who reads the list:
`mx::get_streams()`, used by `mlx/export.cpp` `resolve_stream` (import_function: binds an
imported graph to the FIRST stream of the device in the list, which can be a dead one --
or another thread's thread-bound stream, already wrong today) and by the no-GPU
allocator (CPU streams only). Neither the plugin nor its runtime calls `get_streams`,
`import_function`, or anything that walks all streams; everything else in MLX looks
encoders up by a stream it holds. An MLX fix is cheap and right (pop the entry when the
backend's `new_stream`/`new_thread_unsafe_stream` throws, under the same lock: the
strong guarantee), but nothing the plugin does needs it; ~12 bytes per refusal.

Tests: `//metal:bind_refused_test` (every class of entry point on a fresh thread, through
`rsrc_limit_interpose.dylib`'s `metaljax_test_refuse_queue`, which answers
`-[MTLDevice newCommandQueue]` with nil) and `tests/test_bind_refused.py` (a fresh
`threading.Thread`'s `device_put`, jit call, host read and compile in jax). Both check
that each refused first entry asked Metal for exactly one queue. A surprise from the
latter: jax keeps an array's host copy once asked for it, failed or not, so re-reading
the SAME array object after a refused read raises the same error even once the thread
binds (before the fix: `INTERNAL: Promise destroyed without being set`); a new array
reads fine.

### A compile binds first (2026-11-22)

A compile on a never-bound thread used to lower on MLX's lazily made default stream: a
thread-LOCAL one (`mx::new_stream`, in that thread's own encoder map), the residual source
of "There is no Stream(gpu, N)" above. With queues refused it was also the one entry that
neither escaped nor mapped right: the lowering's first MLX op asked for that stream's
queue, `retire_after_throw`'s `mx::synchronize()` asked for another, and the compile
returned `INTERNAL: metaljax-native: lowering failed: [metal::CommandEncoder] Failed to
make new command queue.` -- two queues, two dead list entries
(logs/jax0120/putcatch/bind/probe/probe-compile.log; again on the v0.32.4 MLX:
logs/jax0120/putcatch/rebase/probe/). Now `CompileAndLoad` calls `BindThread()` after its
argument checks and before the first lowering, and returns the bind's status: a refusal is
`RESOURCE_EXHAUSTED: metaljax: binding the thread's MLX stream: ...` with one queue asked,
and the lowering runs on the thread's cross-thread stream. `LoweringFailure` shares the
mapping's rule (`metal_attempt.h` `IsMachineRefusal`; a host callback's failure is still
told apart first), so a machine refusal met inside a lowering is RESOURCE_EXHAUSTED too.

- **Lock order.** `CompileAndLoad` holds no plugin lock where it binds: it takes the
  submission lock only inside each lowering. A first bind takes that lock itself and gives
  it back before returning -- the acquire-and-release every other entry point's bind makes,
  so no new wait state -- and a bound thread's call takes nothing. A compile nested in a host
  callback runs with the lock yielded and is bound by the execute it is nested in; the lock
  is recursive besides. The arguments of "Why neither can deadlock" above apply unchanged.
- **The price**: a stream and a command queue for every thread that compiles, kept for the
  process like every bound thread's. In jax the compiling thread is the dispatching thread,
  which executes and transfers too, so it binds anyway.
- **Tests**: the compile entry of `bind_refused_test` and `test_bind_refused.py` (a program
  no thread compiled before, compiled on the fresh thread, then run): on the tree without
  this step (`frozen-j012-putcatch-MECH-4a948c24`, the reviewed change as applied) both
  fail on it -- INTERNAL, 2 queues -- and pass every other entry
  (logs/jax0120/putcatch/rebase/evidence/).

### On the v0.32.4 MLX (2026-11-22)

Re-read in the fork (vendor/0.32.4 @ d5cc882a) and re-measured; what the section above
relies on still holds:

- The texts are unchanged and thrown where they were: "[metal::CommandEncoder] Failed to
  make new command queue." by the CommandEncoder constructor (backend/metal/device.cpp),
  "[metal::malloc] Resource limit" / "Attempting to allocate ... greater than the maximum"
  / "[malloc] Unable to allocate" by the Metal allocator's `malloc`. The residency sets
  throw only when the device is set up (set 0 cannot be made), not per buffer; `make_buffer`
  (the no-copy wrap) still returns empty rather than throwing and still skips the limit.
- `new_thread_unsafe_stream` still appends to `all_streams()` before it makes the encoder,
  and `try_emplace` still leaves the map unchanged when the encoder throws: one dead entry
  per refusal, measured again -- 200 refused first entries, 200 queues refused, the list
  15 -> 215 (+200), the next thread bound at 215 (`bind_refused_test` on the final arm;
  logs/jax0120/putcatch/rebase/). Its readers are the same two
  (`export.cpp` `resolve_stream`, the no-GPU allocator), neither reached by the plugin.
  `set_default_stream` still throws only without a GPU backend, so the kept-stream retry
  is unchanged.
- The interposer's selectors are what metal-cpp sends in this build
  (`newCommandQueue`; `newBufferWithBytesNoCopy:length:options:deallocator:` for the wrap),
  both present in libmlx_metaljax.dylib, and both switches took in every run.
- A failed eval now cleans up after itself (mlx/transforms.cpp, #3675/#4556 + fork branch
  29): it signals its events, commits and waits on every stream it touched, and rethrows --
  the FLUSH's failure in preference to its own when that commit finds a failed command
  buffer. So `retire_after_throw` after an eval finds nothing open (two empty command
  buffers and their waits, on the failure path only), and nothing is retired twice in a
  way that matters. A cap refusal whose cleanup commit fails on the device now surfaces as
  "[METAL] Command buffer execution failed: ...", which maps to INTERNAL, where the
  v0.32.0 MLX propagated the refusal itself.
- The owning `allocator::Data` (#4634) changed one arm of the host transfer's staging
  ownership: in the wrapped arm the record's Data, whose destructor runs the deleter, is
  built before `set_data` allocates the shared record, so a bad_alloc there frees the
  staging block during the unwind (on v0.32.0 it freed nothing). `BufferFromHostBuffer`
  now asks the deleter (`FreeStage`) instead of assuming; read from the source, not reached
  by a test.

### A refused shared event (2026-11-22)

Found in review: a refusal of the same class as a queue's that the mapping missed. Every
MLX eval makes an `Event` for its synchronizer before it builds the tape
(mlx/transforms.cpp `eval_impl`), and the Metal `EventImpl` constructor throws
"[Event::Event] Failed to create Metal shared event." when `newSharedEvent` answers nil
(backend/metal/event.cpp; the same text and place in vendor/0.32.0). It is met by a BOUND
thread -- by any evaluation, not only a thread's first -- so far more often than a queue
refusal. Before, an execute returned `INTERNAL: metaljax-native: <name> failed: [Event::Event]
...`, a device copy `INTERNAL: metaljax: copying a buffer: ...`, and a compile `INTERNAL:
metaljax-native: lowering failed: ...` (one event asked each, on the main thread and on a
fresh one; logs/jax0120/putcatch/rebase/review1-failure-paths/event-C1.log, and
rebase/r2/evidence/ for merge17 and the round-1 arm). Now:

- `IsMachineRefusal` matches "Failed to create Metal shared event" too, so `MlxStatus` /
  `Attempted` (the device copies, the buffer's byte exits, the bind) and `LoweringFailure`
  map it to RESOURCE_EXHAUSTED; `RunOnce`'s two mappings (the run's, and an `i1` argument's
  conversion) now use `IsMachineRefusal` instead of their own list of the byte texts, which
  also brings the queue text there. Only the live-buffer limit is cleared and retried by its
  "Resource limit" text (`run_recovering`'s rungs, `CompileAndLoad`'s second lowering). The
  ladders that retire what failed do not tell a refusal apart, and this round leaves them
  as they are: a failure of any text inside `run_recovering` on a compiled program retires
  its compiled graph for good and reruns it eagerly, a generated kernel's failed first
  settle is retired (runtime/msl.cc), and a failed recognizer pass falls back to the plain
  tape (metal_executable.cc). `run_while`'s speculative submit-ahead (runtime/control.cc)
  keeps a text list of its own as well: it drops a failed submission, and the loop reads
  first for the rest of its run, only when `is_oom` or `is_alloc_failure` (the allocator's
  "[metal::malloc]" and "[malloc] Unable to allocate") matches, so a refused event or queue
  there is not absorbed but leaves the loop and is mapped by `RunOnce`. None of the plugin's
  own tests (under Tests, below) meets those ladders' retire arm (each refused call asked for
  exactly one event); the final review's probes did, next.
- What a refused event met there does was measured in the final review, on
  frozen-j012-putcatch-C2-c484e304, by refusing one event at a chosen position in a call and
  then allowing events again (logs/jax0120/putcatch/rebase/review2-failure-paths/):
  - One transient refusal in a program's FIRST execute can come back as no error at all: the
    program is rerun after its compiled path, or for the msl-scan program its generated
    kernel, is retired (the refusal was met in `run_recovering` for the elementwise program
    and in `settle_msl` for the msl-scan program: e-bt-C2.log lines 11 and 834), the call
    returns OK with right values, and nothing tells the user. In e-C2.log line 3 that
    happened for an elementwise program, a constant-folding one, a counted loop with a
    dynamic index (either of its two events), an msl-scan program, the first of a small
    grad's two events and the second of a while loop's nine; the while loop's first and third
    to eighth events (the probe refuses at most eight positions, so its ninth was not
    refused), both of a pure_callback program's, an eigh's and the grad's second returned
    RESOURCE_EXHAUSTED.
  - A program that returned OK stayed slower over the 700 timed calls that followed (its
    retire is for good, above). Refused once over an identical program never refused, median
    of 7 alternating blocks of 100 calls, four runs: the msl-scan program 4.11 / 4.22 / 4.20
    / 4.35x, the counted loop 1.19-1.24x, the small grad 1.07-1.10x, the elementwise program
    1.02-1.05x (cost-C2.log lines 3, 7, 11, 15). The same probe with nothing refused reads
    0.986-1.022x (cost-control-C2.log lines 3, 7), so the elementwise program's ratio is at
    the edge of that noise. The binary before this change (frozen-j012-merge17-665d0763)
    gives 4.23 / 4.42x for the msl-scan program and 1.23 / 1.20x for the counted loop
    (cost-BEFORE.log lines 3, 7), so the cost is not this change's.
  - One refusal in a steady-state execute returned RESOURCE_EXHAUSTED at every position
    probed but two (the first eight of the while loop's nine were probed): the msl-scan
    program's one event and the while loop's second returned OK and right
    (not timed afterwards). A compile returned RESOURCE_EXHAUSTED in each of the six families
    whose compile asks for an event (the counted loop's and the while loop's ask for none).
    Every call after a refusal was right (e-C2.log line 3).
  - A refusal that persists returned RESOURCE_EXHAUSTED every time: the event entries of
    `bind_refused_test` (cc-C2.log lines 19, 23-24, 26, 30-31), and a thread refused every
    event under mixed load (m-C2.log, the RESULT lines 3-79 of 20 runs: 4,846 jit calls,
    4,842 compiles and 4,830 device copies, 14,518 refusals).
  - Whether a machine refusal (an event, a queue, an allocator text, the live-buffer limit)
    should leave the compiled graph and the generated kernels unretired, the way a governor
    refusal (`is_oom`) already does in `run_recovering` and `settle_msl`, is open for Oleg
    and not changed here; the numbers above are what one transient refusal at a first
    execute costs today.
- What it leaves: thrown before the tape, so nothing is encoded and the outputs stay
  unscheduled; the same eval asked again, once Metal makes events, computes them. An
  `async_eval`'s event for a second stream, and a `Fence` when MLX's fast fence is off
  (backend/metal/fence.cpp), make theirs inside the tape loop, where the eval's own cleanup
  runs first. The fast fence is off by default in this build: `MLX_METAL_FAST_SYNCH`
  defaults to 0 (mlx/utils.h) and neither the plugin nor the loader sets it, so the `Fence`
  arm is the default configuration, met whenever one eval computes an array on one stream
  and consumes it on another (mlx/transforms.cpp `needs_fence`). No test reaches those two, and the final review's probes did
  not either: all 41 refusals it backtraced were made at one place in `eval_impl`, 10 of
  them reached through `async_eval` from `run_while`'s `loop_submit`, none through
  `FenceImpl` (review2-failure-paths/e-bt-C2.log).
- Tests: the interposer gained `metaljax_test_refuse_event` (`newSharedEvent` answered nil,
  swapped like the queue switch). `bind_refused_test` runs every entry class with events
  refused, on the main thread and on a fresh one: an execute, a device copy and a compile
  must return RESOURCE_EXHAUSTED naming the event with at least one event asked (one each,
  measured), the rest work or return the same (all four work: they evaluate nothing, 0
  events asked), and the next call works. `test_bind_refused.py`
  `test_a_refused_event_is_resource_exhausted` does the same in jax (jit call,
  `device_put(may_alias=False)`, a copy to pinned host memory, a compile; device_put and a
  host read). Both fail on the arm before this step (frozen-j012-putcatch-C1-0d61b822:
  INTERNAL, 12 failed checks in bind_refused_test, all of them the event entries) and on
  merge17 (22, the queue entries' too), and pass on frozen-j012-putcatch-C2-c484e304
  (logs/jax0120/putcatch/rebase/r2/evidence/, r2/cc-C2.log).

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
  thread whose first MLX work was a compile had a thread-LOCAL stream (`mx::new_stream`,
  inserted into its own thread-local map; destroyed at thread exit, touching only that
  map) -- until 2026-11-22, when `CompileAndLoad` began binding first. MLX's compile cache is thread-local too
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
