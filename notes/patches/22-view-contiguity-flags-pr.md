# Branch `fix-0.32.5/view-contiguity-flags` -- carried clean (test only)

Old: `fix-0.32.4/view-contiguity-flags` (patch 28, head 773beddc0). New head: a29dc6d4b on v0.32.5 (cfc675e9). Patch: `22-view-contiguity-flags.patch`.

## Port to v0.32.5

Same diff (the merge into vendor/0.32.5 needs the same test_ops.py union as before, after 09's test).

## Does it still do what it says? (read off the v0.32.5 code)

#4915 (5c8b09e8) changed the contiguity flags after a view/reshape (contiguous = true and data_size = size when the result is row or col contiguous): the test pairs uint8 views of a vector and of a transpose with col-contiguous arrays in binary, ternary and compiled kernels, so it now also guards #4915's flags. Expected to keep passing.

## Planned check (written before the build)

Run test_view_contiguity on vanilla v0.32.5 and fork (gpu, cpu).

## Built and run (2026-11-30; branches.tsv column 10, README.txt)

test_view_contiguity ok on vanilla and fork (gpu, cpu)

---

## The fix-0.32.4 note (unchanged below this line)

# Branch `fix-0.32.4/view-contiguity-flags` — test-only

Old: viewflags 0011/0012: #4587 (a6bd05341 -> f56ab23d) and #4588 (569f86865 -> 6a1b7f77), both v0.32.4 + fork test e1764415c.

Both upstream fixes are in the base: dropped (0011 view-last-axis-stride had no fork test and disappears entirely).

Fork test carried clean; the integration merge unions it with 09's test.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_view_contiguity` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
