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
