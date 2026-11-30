# Branch `fix-0.32.5/scan-grid-rows` -- test commit only (#4430 is in v0.32.5)

Old: `fix-0.32.4/scan-grid-rows` (patch 08, head 134b4dd1d). New head: 7d538bff8 on v0.32.5 (cfc675e9). Patch: `08-scan-grid-rows.patch`.

## Port to v0.32.5

The #4430 cherry-pick (b705816d8) drops: patch-id identical to c5afbf39, in v0.32.5 (drop-evidence.txt). The fork test commit 134b4dd1d applies clean on v0.32.5 (same diff).

## Does it still do what it says? (read off the v0.32.5 code)

What the test now guards: #4430 itself, as a regression test. `test_scans_strided_rows` puts size-1 slices of rows up to 4096 wide between live canaries, which is what showed the overrun on vanilla v0.32.4 where #4430's own `test_scan_does_not_write_past_the_output` is flaky (its canaries are not interleaved). Expected to pass on vanilla v0.32.5 now.

## Planned check (written before the build)

Run test_scans_strided_rows on vanilla v0.32.5 and vendor/0.32.5 (gpu, cpu): expected ok on both. If upstream would take it, it is a test-only PR strengthening #4430's test.

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

test ok on vanilla and fork (gpu, cpu): a regression test for #4430

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/scan-grid-rows` — upstream #4430 cherry-picked + fork test

Old: `fix/scan-grid-rows` (417d56fed). That commit fixed three things on
v0.32.0: (1) the strided kernel's grid over-counting rows, (2) broadcast
(stride-0) inputs counted in the logical shape instead of the data, and (3)
a sliced size-1 scanned axis whose stride says nothing about the data
("every element is its own scan"), whose column blocks ran past the data.

On v0.32.4:

* (1) is upstream #4420 (e64d3617, v0.32.3, "Fix Metal grid sizing for
  strided scans").
* (2) is covered by v0.32.4's `get_2d_grid_dims` (stride-0 dims skipped);
  the fork test's broadcast section passes on vanilla.
* (3) is **NOT in v0.32.4**: it is upstream #4430 (c5afbf39, "Fix
  strided_scan reading/writing out-of-bounds", on main, not tagged), which
  bounds the strided kernel's columns by the input's data size. On vanilla
  v0.32.4 `cumsum(x[:, 63:], axis=0)` of a (1, 64) row writes past its
  1-element output, `cumsum`/`cummax` of `(1, 4096)[:, 7:]` return wrong
  values and clobber live arrays, and the process ends in a GPU address
  fault (`review1-accounting/scan_oob.out`, `fix1/probes/scan-b08-alone.out`).

Round 0 dropped this branch's code as "superseded by #4420" on the strength
of the fork test passing on vanilla. That was wrong: the test's size-1
cases were 2-5 elements, too small to show the overrun (review finding,
fix round 1).

## Commits (on v0.32.4)

1. `b705816d8` -- #4430 cherry-picked with `-x` (upstream message kept;
   includes upstream's `test_scan_does_not_write_past_the_output`; clean).
2. `8646bea66` -- the fork test `test_scans_strided_rows`, now with
   size-1 slices of rows up to 4096 wide whose small outputs sit between
   live canaries.

The fork's own row counting (rows from `data_size / (size * stride)`, a
size-1 branch) is **not** carried: with #4420 + #4430 every sweep case is
right (below), so the remaining v0.32.0 code would be dead weight.

## Evidence (fix round 1)

| check | vanilla v0.32.4 | 08 alone (8646bea66) | integration 5ecdf356 |
|---|---|---|---|
| review probe `scan_oob_probe.py` (5 trials x 5 shapes x 3 ops), gpu | BAD + GPU address fault | 0/75 | (suite) |
| same, cpu | 0/75 | 0/75 | |
| `test_scans_strided_rows` gpu (2 reps) | **FAIL** (`cumsum (1, 64)[:, 63:]`) | ok | suite |
| `test_scans_strided_rows` cpu | ok | ok | suite |
| `test_scan_does_not_write_past_the_output` (#4430's own) gpu | ok here, but FLAKY on vanilla: review 3 saw it FAIL (subtest n=512, off=400; `review3-accounting/tests-A-small.log`). Its canaries are not interleaved, so the outcome depends on memory contents; the fork test is the reliable detector | ok | suite |
| sweep `fix1/probes/scan_oob_sweep.py` (1040 cases, canaries), gpu | GPU hang/fault (not completed) | canaries 0 bad; 20 value mismatches, all EXCLUSIVE cumsum/cumprod of a broadcast input over an axis > 32 (pre-existing, see below) | |
| same, cpu | -- | 0/1040 | |

Logs: `fix1/branch-py/branch-tests.log`, `fix1/branch-py/08-test-vanilla-vs-branch.log`,
`fix1/probes/`.

## Separate upstream bug found on the way (not this branch; not fixed)

An EXCLUSIVE strided scan done in place (the input is copied into the
output first -- a broadcast or otherwise non-contiguous input -- or the
input is donated) over an axis longer than 32 is wrong on the GPU: each
32-row chunk writes the first row of the next chunk (`index_y + 1`) before
that row is read. Only non-idempotent ops show it (cumsum, cumprod;
cummax/cummin are immune). Same on vanilla v0.32.4, upstream main, the
v0.32.0 fork and this branch (`fix1/probes/diag2.out`: 24/720 cases on every
build). The plugin never asks MLX for an exclusive scan (every
`mx::cum*` call passes `inclusive=true`), so metaljax cannot reach it;
reported for the upstream bug list, fix deferred past 0.12.0.

## Tests (MLX suite, test files from vendor/0.32.4)

See `fix1/suite/` for the fork arm on 5ecdf356; vanilla rows above.

## Fix round 4 (message only)

Head 8646bea66 -> 134b4dd1d (old head kept as `backup-r3/scan-grid-rows`),
tree identical. The commit message no longer says upstream's
`test_scan_does_not_write_past_the_output` passes on v0.32.4 without #4430:
review 3 saw it fail there (subtest n=512, off=400,
`review3-accounting/tests-A-small.log`), earlier runs saw it pass, so it is
flaky on vanilla and the fork test is the reliable detector. The over-long
line is re-wrapped.
