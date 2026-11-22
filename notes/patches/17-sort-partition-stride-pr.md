# Branch `fix-0.32.4/sort-partition-stride` — upstream cherry-pick

Old: viewflags 0021: backport 319197664 of #4807.

#4807 (f06dd4dc), main only: original cherry-picked -x (clean). 27 sort-row-count is stacked on this branch.

Upstream test changes included.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_sort` | 2xFAIL | 2xok | ok | 2xok |
| `test_partition` | 2xok | 2xok | ok | 2xok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
