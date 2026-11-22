# Branch `fix-0.32.4/gather-scatter-data-size` — upstream cherry-pick

Old: viewflags 0023: backport 18861c21f of #4724.

#4724 (06122f8b), main only: original cherry-picked -x (clean).

Upstream test included.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_indexing_large_strided_view` | 2xFAIL | 2xok | skipped | 2xskipped |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
