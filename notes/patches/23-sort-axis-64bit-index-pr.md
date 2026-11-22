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
