# Branch `fix-0.32.5/view-misaligned-offset` -- carried (3-way, same +/- lines)

Old: `fix-0.32.4/view-misaligned-offset` (patch 09, head fe81911b2). New head: 4c81c6492 on v0.32.5 (cfc675e9). Patch: `09-view-misaligned-offset.patch`.

## Port to v0.32.5

Applies with a 3-way merge: #4915 (5c8b09e8) edited the share branch of the same `View::eval_gpu` / `View::eval_cpu` (contiguous flag and data_size after a view that becomes row/col contiguous). Our hunks (the `in.offset() % obytes == 0` condition on the CPU, the Vector copy for a row-contiguous input in the copy branch on both) are disjoint from it.

## Does it still do what it says? (read off the v0.32.5 code)

Read the merged functions (gpu/primitives.cpp View::eval_gpu, cpu/primitives.cpp View::eval_cpu): upstream's flag update lives in the share branch, which our condition only narrows; the copy branch is ours. Still does what the note says.

## Planned check (written before the build)

Build; test_view_misaligned_offset on vanilla v0.32.5 (re-establish the misread count, 74 on v0.32.4, all CPU-made) and vendor/0.32.5 (0); tests/test_misaligned_view.py through the plugin.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; test_view_misaligned_offset FAIL on vanilla (74 misread views, as on v0.32.4), ok on fork

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/view-misaligned-offset` — the remainder over upstream #4585

Old: `fix/view-misaligned-offset` (6e66b15b6 + test commit 0e4a10072, the
misview item). Upstream #4585 ("Fix mx.view misaligned offset", 9c5d5690,
v0.32.4) is the GPU condition (`in.offset() % obytes == 0` in
`View::eval_gpu`, General copy otherwise). Re-written on the tag as one
commit (fix + the extended test).

## The remainder

* **CPU half:** `View::eval_cpu` on v0.32.4 still shares a misaligned
  buffer. On unified memory GPU kernels read CPU-stream arrays in place, at
  the aligned-down address, so a view made on the CPU stream and read on the
  GPU is misread. `test_view_misaligned_offset` on vanilla v0.32.4: **74
  misread views, all made on the CPU** (`vanilla-probes/t0320-*.log`).
* **Contiguous copy:** the copy branch now also receives row-contiguous
  (misaligned) inputs; copying them with `CopyType::Vector` instead of
  General (1.37 vs 1.93 ms per 256 MB on GPU, 3.9 vs 63.7 ms on CPU, measured
  on v0.32.0). Applied to both backends; inputs that reached the branch
  before keep General.

## Proposed upstream PR

Title: "Copy a view whose byte offset is misaligned for its new type, on the
CPU too". Body: the commit message. Natural follow-up to #4585.

## Validation

`test_view_misaligned_offset`: vanilla FAIL (74 CPU-made views), fork PASS,
both devices. Builds standalone.


## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_view_misaligned_offset` | FAIL | ok | FAIL | ok |

## Own tests on this branch alone (fix round 1)

Built with Python bindings on its own base (no other fork branch) and run
against its own test file, GPU and CPU: all ok (`fix1/branch-py/branch-tests.log`).
