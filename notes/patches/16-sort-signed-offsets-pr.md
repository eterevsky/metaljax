# Branch `fix-0.32.5/sort-signed-offsets` -- carried (3-way, same +/- lines)

Old: `fix-0.32.4/sort-signed-offsets` (patch 22, head 3618959af). New head: 673365d0d on v0.32.5 (cfc675e9). Patch: `16-sort-signed-offsets.patch`.

## Port to v0.32.5

Applies via 3-way: kernels/sort.h carries #4807 (f06dd4dc) in v0.32.5, which the 0.32.4 fork had as branch 17; sort.metal gained bool instantiations (#4861).

## Does it still do what it says? (read off the v0.32.5 code)

The patched sort.h is the 0.32.4 fork's code (the naive 3-way merge of vendor/0.32.4 onto v0.32.5 is clean in sort.h and equals vendor/0.32.5).

## Planned check (written before the build)

Build; its tests (rows past 2^32 elements) on vanilla and fork.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

build ok; suite no difference

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/sort-signed-offsets` — test-only + fork perf commit

Old: viewflags 0028: #4252 (aa6f5d931 -> 052d4281, v0.32.1, patch-id identical) + fork test 0d592c83e + fork sort_row_loc 605d7e64a.

#4252 is in the base: dropped.

Fork test re-attached (union with upstream test_sort additions, test file only); sort_row_loc (32-bit index arithmetic for the row offset, 1.47x -> 1.02x on short-row sorts, measured on v0.32.0) carried clean.

## Performance on v0.32.4 (review 3)

The 1.47x figure above was measured on v0.32.0. Review 3 re-measured on
v0.32.4: vanilla v0.32.4 vs this branch built alone on v0.32.4, GPU sort
time, minimum of 30 timed evals after 5 warm-up evals
(`review3-accounting/sortperf.py`; numbers from
`review3-accounting/tests-B.log`, "sortperf 1"):

| case | vanilla v0.32.4 | this branch | speed-up |
|---|---|---|---|
| f32 (1024, 256, 16) along axis 1 | 0.493 ms | 0.389 ms | 1.27x |
| u8 view (2**20, 8) (columns 8:16 of a (2**20, 64) array) | 5.07 ms | 4.66 ms | 1.09x |
| multi-block f32 (64, 4096, 16) along axis 1 | 0.917 ms | 0.877 ms | 1.05x |

A second pass ("sortperf 2" in the same log) agrees within 0.03 ms per
cell. The gain on v0.32.4 is smaller than on v0.32.0 and has the same sign
in every case.

Final integration (2026-11-21, logs `mlxfinal/`): the commit message of the
branch tip now quotes these v0.32.4 numbers next to the v0.32.0 ones
(message only, tree 0f88bcac unchanged): head 12d50adc3 -> 3618959af.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_sort_row_offsets_past_2_32` | 2xok | ok | ok | 2xok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
