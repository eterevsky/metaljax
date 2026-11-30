# Branch `fix-0.32.5/temporary-fence-tracking` -- carried clean (cherry-pick, same diff)

Old: `fix-0.32.4/temporary-fence-tracking` (patch 01, head b5a9f8f75). New head: 9e46f2b57 on v0.32.5 (cfc675e9). Patch: `01-temporary-fence-tracking.patch`.

## Port to v0.32.5

Applies unchanged. The only neighbour change in `end_encoding` is #4711's `#ifndef NDEBUG registered_data_ptrs_.clear()` (compiled out in the Release build).

## Does it still do what it says? (read off the v0.32.5 code)

The temporaries-erase loop this patches is unchanged in v0.32.5 (device.cpp end_encoding, 488-492 before the patch). #4711 (5ee1e8ed) changed which arrays become temporaries: `AsStrided::eval_gpu` no longer adds its copy (it is donated to `out`), MaskedScatter no longer adds `mask_flat`, and `reshape_in_eval` now adds its allocated output. The fix keeps every temporary whose buffer a previous encoder wrote in the fence bookkeeping, whichever primitive made it, so it still does what this note says.

## Planned check (written before the build)

Build + `notes/data/mlx-cbuf-repro/repro_c.py` (default budget and MLX_MAX_OPS_PER_BUFFER=1), as in the last rebase; the 8B canary and the row-11 overlap battery at the gate.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

standalone build ok, 0 warnings; MLX suite: no new failure; repro_c probe not run (not in this pass)

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/temporary-fence-tracking` — carried clean

Old: `fix/temporary-fence-tracking` (72729f3ef, patch 0002, `notes/patches/
fix-temporary-fence-tracking-pr.md`, `notes/mlx-patch-diagnosis.md`). Still
needed: the `end_encoding` temporaries-erase loop it patches is unchanged in
v0.32.4 (device.cpp:461-465) and on upstream main. Its companion #4099
(36a9cf468) is upstream since v0.32.1 and dropped. Message unchanged plus the
Claude trailer (the original lacked it).

In the integration branch it merges with 04's in-flight wait and #4689's
`wait_in_flight` block without conflict; the composed `end_encoding` keeps the
temporaries loop inside the lock (this fix), then input waits, then #4689's
walk, then the donation wait.

Validation: `notes/data/mlx-cbuf-repro/repro_c.py` and repro_a/b (probe
table); the 8B canary and row-11 overlap battery are model-sized -> gate phase.
