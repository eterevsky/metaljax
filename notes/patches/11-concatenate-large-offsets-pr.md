# Branch `fix-0.32.4/concatenate-large-offsets` — upstream cherry-pick

Old: viewflags 0015: backport cc720dd0c of #4758.

#4758 (df46f584) is on upstream main, not in v0.32.4: the ORIGINAL is cherry-picked with -x (clean); the v0.32.0 adaptation is retired.

Upstream test included.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_concatenate_large_offsets` | 2xFAIL | 2xok | ok | 2xok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
