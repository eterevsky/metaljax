# Branch `fix-0.32.5/skip-empty-finalize` -- carried (stacked on the new 04); comment and message updated

Old: `fix-0.32.4/skip-empty-finalize` (patch 05, head f0e742f82). New head: a0a4db435 on fix-0.32.5/donate-through-stream-pins. Patch: `05-skip-empty-finalize.patch`.

## Port to v0.32.5

Applies clean on the re-ported 04. The comment in `gpu::finalize` and the commit message named `eval_impl`'s inline back-pressure (`n_active_tasks() > MAX_ACTIVE_TASKS`, `wait_for_one()`), which #4882 (a3a610bb) moved into `scheduler::wait_for_capacity`; both now describe that function. Code unchanged.

## Does it still do what it says? (read off the v0.32.5 code)

`wait_for_capacity` (v0.32.5 scheduler.cpp:97-116) finalizes every open GPU stream when more than 10 tasks are in flight or (n > 0 and over the memory limit), then waits for the count to drop, so the empty-buffer case is the same and there is always an in-flight buffer when it waits. `Fence::wait` / `Fence::update` still add their completion handlers after a dispatch (fence.cpp:84, 134), and only `signal_event` / `wait_event` encode on the buffer directly, so `is_empty()` still covers every way to write to it.

## Planned check (written before the build)

Built standalone and in vendor/0.32.5 (0 warnings); MLX suite (see README). Review F4 (pins of primitives that encode nothing stay while finalize skips the commit): bounded, by reading and by probes/pins_unencoded.py (20 x 64 MB arrays viewed on a second GPU stream: 0 MiB retained; with a failing eval after each view: 64 MiB, the same as vanilla v0.32.5, i.e. one array held by the exception, not twenty) -- at the end of a normal eval every stream that touched an output gets the fence update / event signal, so its buffer is not empty, and a failed eval's cleanup synchronizes (commits) every stream it touched. Not re-run: the note's 40-matmul reproduction (needs dispatch_stats from C++); its numbers are labelled v0.32.0 in the message.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; message/comment re-pointed and versions labelled; F4 pins probe: bounded (0 MiB normal path; 64 MiB = vanilla on the failing-eval path)

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/skip-empty-finalize` — carried clean, stacked on 04

Old: `fix/skip-empty-finalize` (53659d2a1, patch 0006, `notes/patches/skip-
empty-finalize-pr.md` for the measurements). The commit applies unchanged but
needs `ended_fences_` from the donate branch (q3 trial: `device.h:121: use of
undeclared identifier 'ended_fences_'` without it), so the branch is cut from
`fix-0.32.4/donate-through-stream-pins`. Patch: this branch's own commit,
apply after 04.

Re-checked against v0.32.4: no new way of encoding into the command buffer
appeared (`Fence::wait`/`Fence::update` dispatch through the encoder; only
`signal_event`/`wait_event` encode on the buffer directly), so `is_empty()`'s
four terms still cover every write. #4556's eval-cleanup finalize goes
through the same `gpu::finalize`.

For an upstream PR without the donate change, `is_empty()` needs its own
"an encoder ended into this buffer" flag in place of `ended_fences_`.

Known limitation (review 2, nit, not fixed): `is_empty()` does not look at
`pinned_`, the stream pins that 04 adds.
- The case: a primitive whose eval_gpu encodes no kernel (a view or
  reshape-style op) but still pins its inputs, and nothing else has been
  encoded into the buffer.
- `gpu::finalize` then skips the commit. Those pins, and the
  `shared_ptr<Data>` they hold, stay alive until the next commit on that
  stream. Before 05, finalize always committed and released them.
- The synchronizer stream is safe, because its event signal makes the buffer
  non-empty. Only a secondary GPU stream that then goes idle keeps the
  buffers.
- The effect is memory retention only, never wrong values. The plugin runs
  one stream per thread and is not affected.
- The cheap fix, for the upstream PR or a later fork round: when `is_empty()`
  is true, release `pinned_` in finalize at once, since no kernel in the
  buffer reads them. It is left out here because it would change the vendored
  build after the R4 validation.

Validation: builds on its base; MLX suite on the integration branch.

Fix round 4: rebased onto the new 04 (93adc0d8a, which only adds a test);
head ae94381a4 -> f0e742f82, range-diff identical
(`fuse8/nits/rangediff-05.txt`), old head kept as `backup-r3/skip-empty-finalize`.
