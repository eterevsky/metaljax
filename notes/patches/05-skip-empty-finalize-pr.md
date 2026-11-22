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
