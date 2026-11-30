# Branch `fix-0.32.5/donate-through-stream-pins` -- RE-PORTED: 03->04 stack rebased, one union in end_encoding

Old: `fix-0.32.4/donate-through-stream-pins` (patch 04, head 93adc0d8a). New head: b93579b46 on fix-0.32.5/dispatch-counter. Patch: `04-donate-through-stream-pins.patch`.

## Port to v0.32.5

Cherry-picked onto fix-0.32.5/dispatch-counter. One conflict, `CommandEncoder::end_encoding`: upstream's `#ifndef NDEBUG registered_data_ptrs_.clear()` (#4711) and our `generation_++` / `ended_pins_` block were adjacent additions; resolved as a union (both kept, upstream's first). The test commit applies clean. No library line of the patch changed.

## Does it still do what it says? (read off the v0.32.5 code)

Read on v0.32.5: `allocator::Data` is the same class as on v0.32.4 (the pin word sits where it did; #4711 added NDEBUG-only members to `Allocator`, not to `Data`). `gpu::eval` (metal/eval.cpp) is v0.32.4's plus an NDEBUG `verify_graph` after our pinning loop. `SliceUpdate::eval_gpu`: upstream added an `out.size() == 0` early return (777d7417) BEFORE our donation arm and the 64-bit `large = exceeds_int32(upd) || exceeds_int32(out)` (9d5b21d3) after it; neither touches the donation. The scheduler's count is now atomic and `eval_impl` calls `wait_for_capacity` (a3a610bb); our completion handler still releases the pins before `completion()` (= `notify_task_completion`), so the order the note promises holds. New buffer-lifetime neighbours (#4711): `AsStrided` donates its copy to `out` instead of holding it as a temporary, `reshape_in_eval` adds its output as a temporary, MaskedScatter drops `add_temporary(mask_flat)`; none of them is an operand of a slice update's donation by construction, but only the tests can say the in-flight semantics hold.

## Planned check (written before the build)

Build; `python/tests/test_memory.py` `test_slice_update_donates_past_an_in_flight_read` on the GPU at the default budget and at MLX_MAX_OPS_PER_BUFFER=1 (and its CPU leg); `mlxrebase/probes/donate_pins2.py MODE=async` (expect 0/16 wrong reads, ~+7 MiB peak) at both budgets; vanilla v0.32.5 must still copy (+71 MiB). Optional: re-build the negative control (`fuse8/nits/negctl-on-04.diff`) on the new 04 and check 16/16 wrong reads with the wait off. Plugin: execute_test.py donation / kv_race / threads cases; models.md decode rows.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; test_memory donation test ok on fork (default, ops=1, cpu leg), FAIL on vanilla v0.32.5 (copies, +142 MiB peak); MLX suite gpu/cpu: no new failure

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/donate-through-stream-pins` — the fork's own change, re-ported to v0.32.4

**Not a backport; upstream has nothing like it.** Old: `fix/donate-through-stream-pins`
(3eb41d5f2, patch 0005, `notes/patches/donate-through-stream-pins-pr.md` holds
the original motivation and model numbers). Stacked on
`fix-0.32.4/dispatch-counter` (03): it reports its donated/copied counts
through `metal::DispatchStats`. Patch: `04-donate-through-stream-pins.patch`
(this branch's own commit; apply after 03).

## What changed in the port (real work)

Upstream #4634 ("Fix foreign buffer ownership", 5dbe9991, in v0.32.4):

* `array::Data` is now `using Data = allocator::Data` -- the allocator owns
  what it mallocs, a foreign (zero-copy) buffer carries a deleter, and the
  `Deleter` alias is gone;
* `array::is_donatable()` also requires `data->is_owned()`.

Decisions taken:

1. **The pin word moves into `allocator::Data`** (private `pins_`, accessor
   `pins()`, `kNoPins`). Pins are per BUFFER -- every array that shares the
   storage (views, donated outputs) holds the same Data -- and Data is the
   per-buffer ownership record, so the holder count lives next to the use
   count it explains. A side table keyed by the Data pointer would cost a
   lookup per pin and need its own lifetime protocol. 8 bytes per buffer,
   untouched by CUDA. Data's move constructor leaves the target unpinned: a
   Data is only moved on its way into the shared_ptr arrays hold, before
   anything can pin it.
2. **`is_donatable(true)` requires an owned buffer too**, as the strict test
   now does: a zero-copy wrap of foreign memory is never donated, through
   pins or not.
3. **#4689's `end_encoding(wait_in_flight)` does not replace the fork's
   in-flight fence list.** #4689 (36969c09, the v0.32.4 tag commit) makes
   `Fence::wait` end the encoding and wait on every fence still mapped in
   `prev_ce_outputs_`. That map is keyed by OUTPUT buffer: an encoder that
   read the donated buffer and whose outputs have all been superseded by
   later writers is no longer in it. `inflight_fences_` holds every encoder
   that has ended and whose command buffer has not completed, which is the
   set a donated write must follow. The two waits sit side by side in
   `end_encoding` and share `waiting_on`, so a fence both name is waited on
   once.
4. **The eval context is reset by a scope guard** in `gpu::eval`. Since
   #3675 (v0.32.1) an eval whose primitive throws leaves the process usable;
   without the guard a throwing `eval_gpu` left `ctx.stream` set on that
   thread, so a later `is_donatable(true)` outside any eval would have seen
   through pins. A donation made before the throw still orders the encoder.

5. **Fix round 1 (review):** the holder count (`shared_ptr::use_count()`, a
   relaxed load) is read before the pin word, and an acquire fence now sits
   between the two reads -- arm64 may otherwise satisfy the earlier relaxed
   load after the later acquire one, undoing the order the equality relies
   on (review probe `review1-port/probes/pin_race.cc`: the shipped order was
   wrong 0 / 212.6M times, a word-first control 7 times; the fence makes the
   order a guarantee rather than an observation). The pin word stores the
   stream index in 16 signed bits; stream indices are global and never
   reused, so a pin from a stream past INT16_MAX is now recorded as mixed
   (the strict test) instead of wrapping onto another stream's index, and an
   eval on such a stream never donates through pins.

6. **Known hazard, shared with upstream (review 3).** The commit's
   completion handler captures the encoder (`this`) and, when the command
   buffer completes, touches its `inflight_fences_` under `outputs_mtx_`.
   That is the same hazard class as upstream's own `end_encoding` handler
   (v0.32.4 `device.cpp:497`, `[this, ...]`, which erases from
   `prev_ce_outputs_` under the same mutex): the encoders of a non-main
   thread live in a `static thread_local` map (`get_command_encoders()`),
   so an encoder destroyed at thread exit could be touched by a handler
   that runs later. This branch adds a second such touch; it does not
   create the class, and a fix belongs with upstream's handler. The
   plugin is not exposed: its encoders are global and never destroyed.

Mechanical: the `CommandEncoder` constructor takes `ResidencySets&` (#4211);
the completion handler keeps upstream's `mutable` and the
`Error`/`Event` types of #3742; `d->pins` became `d->pins()`.

## Proposed upstream PR

Title and body: the branch commit message (it carries the port notes as its
last two paragraphs, which an upstream PR would drop).

## Consumer impact (plugin stage)

* `plugin-native/metal/metal_executable.cc:396-413` (`DealiasOutputs`) asks
  `is_donatable(true)` of outputs; a non-owned (foreign) output now answers
  false, so it is copied for the no-alias contract where v0.32.0 might have
  let it through. Host-ingest zero-copy buffers (`metal_client.cc:915`) are
  the case to re-check.
* `mx::detail::EvalContext`, `eval_context()`, `is_donatable(bool)`,
  `DispatchStats::slice_update_{donated,copied}` keep their v0.32.0 names.

## Validation (MLX level)

* Builds standalone on its base (`branch-builds/donate-through-stream-pins.log`;
  fix round 1 head d43dd0d87: `fix1/branch-builds/`), and was probed ALONE
  (Python build of this branch on 03, `fix1/branch-py/branch-tests.log`):
  `donate_pins2.py` async 0/16 wrong reads, +7 MiB peak; same-eval +71 MiB
  (strict copy); async at `MLX_MAX_OPS_PER_BUFFER=1` 0/16, +7 MiB.
* `probes/donate_pins.py` / `donate_pins2.py`: donation through an in-flight
  pin happens (peak +7 MiB vs vanilla's +71 MiB copy) and **no ordering
  failure was observed** (0/16 reads saw the written cache) at the default
  budget and with `MLX_MAX_OPS_PER_BUFFER=1`.
* **Negative control (review 2, `review2-port/negctl.out`, `negctl.diff`).**
  The review built 5ecdf356 with an environment switch
  (`MLXREV_NO_INFLIGHT_WAIT=1`) that drops the in-flight fence wait. Then
  `donate_pins2.py MODE=async` gave:
  - wait OFF: **16/16** reads saw the write;
  - wait ON: **0/16**.

  Both arms donated (+7 MiB peak). So on this probe the in-flight fence wait
  is necessary and sufficient for the ordering. The gate no longer needs to
  build a negative control.
* The plugin's own tests do NOT cover this ordering. R4 relinked to the
  wait-OFF library passes all 601 of its donation, concurrency, failed-eval,
  command-buffer, gc, noalias and alias tests (`review2-port/plugin.out`).
  The reason: in the plugin's decode shape, the slice update mostly copies
  instead of donating through in-flight pins. Separate-execute updates copy
  16/16; a fori_loop donates 2 times and copies 62 (`review2-port/kvdbg.out`).
  The ordering is therefore covered only at MLX level, and the claimed
  donation benefit has not been measured through the plugin (gate item).
* **Review 3: no plugin-level probe can detect a missing in-flight wait.**
  The plugin probes `kv_race` and the donation threads probe
  (`review2-port/plugin-logs/`: `*_kvrace.log`, `*_threads_*.log`) and
  `kv_inplace_race` (`review3-port/`: `battery.out`, `smoke*.out`,
  `logs/`) were run on R4 and on R4 relinked to the wait-OFF library
  (`NEG_*` logs). In `kv_inplace_race` the
  slice updates DO donate through pins (36 of 48 donated, 12 copied:
  `review3-port/logs/R4_race_debug_ops2_NT1.log`), yet the wait-OFF build
  also gives 0 errors in every configuration. So the MLX-level negative
  control above -- `donate_pins2.py MODE=async` on the wait-OFF build
  (`review2-port/negctl.out`, `negctl.diff`) -- is the only detector of a
  missing in-flight wait.
* MLX python suite on the integration branch, GPU and CPU (`suite/`).
* Model-sized donation and fence checks (row 11 overlap battery, decode-loop
  rows) belong to the gate phase.

## Fix round 4: the negative control as a test on this branch

New commit on the branch: `93adc0d8a` "Test that a donated slice update
waits for an in-flight read". Head d43dd0d87 -> 93adc0d8a; the old head is
kept as `backup-r3/donate-through-stream-pins`. Library code is unchanged:
the commit only adds
`test_memory.TestMemory.test_slice_update_donates_past_an_in_flight_read`.
05 is rebased onto it (ae94381a4 -> f0e742f82, range-diff identical).

The test is `probes/donate_pins2.py MODE=async` in the suite's style: a
64 MB cache is read by a slow matmul chain plus a sum, committed with
`async_eval` and not waited for, then updated by `slice_update` in the next
eval, 16 times. It checks that every sum saw the pre-update cache and that
the final cache is right. The Python bindings do not expose
`DispatchStats::slice_update_donated`, so it checks the donation through
peak memory: the peak above the start must stay below half the cache.

Runs (`fuse8/nits/test04/battery.out`, one lock hold; test file at the new
head; library = 04 built alone):

| arm | result |
|---|---|
| 04 alone (review 3 build of d43dd0d87), GPU | ok 5/5; ok at `MLX_MAX_OPS_PER_BUFFER=1`; ok with `DEVICE=cpu` (the test pins the GPU stream) |
| 04 + `negctl.diff`, `MLXREV_NO_INFLIGHT_WAIT=1` (wait OFF) | FAIL 5/5: 16 of 16 sums saw the written cache; FAIL at ops=1 (15 of 16) |
| same build, switch unset (wait ON) | ok 5/5 |
| vanilla v0.32.4 | FAIL: it copies, peak +74,449,492 bytes (71 MiB) |

The wait-OFF build is `mlx-rebase-build-src-fuse8-04neg` (04 + negctl.diff,
`fuse8/nits/negctl-on-04.diff`, 17F109 toolchain, 0 warnings,
`fuse8/nits/build-04neg.log`).
