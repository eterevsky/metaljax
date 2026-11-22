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
