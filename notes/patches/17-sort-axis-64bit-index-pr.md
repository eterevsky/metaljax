# Branch `fix-0.32.5/sort-axis-64bit-index` -- carried clean

Old: `fix-0.32.4/sort-axis-64bit-index` (patch 23, head f9cc23116). New head: 3d15545ce on v0.32.5 (cfc675e9). Patch: `17-sort-axis-64bit-index.patch`.

## Port to v0.32.5

Same diff.

## Does it still do what it says? (read off the v0.32.5 code)

metal/sort.cpp has no commit v0.32.4..v0.32.5; kernels/sort.h only f06dd4dc (#4807, = old 17, already in the fork); sort.metal gains bool instantiations (ebe3de60, #4861). So the patched code is the shipped one.

## Planned check (written before the build)

Build; its tests.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; test_sort_axis_strides_past_2_31 3 subtests FAIL on vanilla gpu, ok on fork

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/sort-axis-64bit-index` — the fork's own fix, re-ported (mechanical)

Old: `fix/sort-axis-64bit-index` (760852ab5, viewflags 0029, `notes/patches/
sort-axis-64bit-index-pr.md` from the viewflags diff). Still needed: v0.32.4
and upstream main both have `int in_stride_sorted_axis` (metal/sort.cpp:40-41)
and `int stride_sorted_axis` (:139).

Port: the kernel hunks (sort.h) apply as-is. In sort.cpp upstream replaced the
min/max `check_strides` contiguity test with a collapsed `single_dim` test
that already works on int64 strides, so that hunk is dropped; the three
stride declarations become `int64_t`. Test: union with upstream's new
`test_sort_transposed`. The commit message says so.

Validation: `test_sort_axis_strides_past_2_31` (CI-gated, ~4 GB): vanilla /
fork in the test table. Builds standalone.


## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_sort_axis_strides_past_2_31` | 6xFAIL | 2xok | ok | 2xok |

## Own tests on this branch alone (fix round 1)

Built with Python bindings on its own base (no other fork branch) and run
against its own test file, GPU and CPU: all ok (`fix1/branch-py/branch-tests.log`).
