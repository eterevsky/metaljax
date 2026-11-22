# Branch `fix-0.32.4/pad-large-offsets` — upstream cherry-pick

Old: viewflags 0016: backport 57ee713fe of #4744.

#4744 (afc03c51), main only: original cherry-picked -x (clean).

Upstream test included.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_pad_large_offsets` | 2xFAIL | 2xok | ok | 2xok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
