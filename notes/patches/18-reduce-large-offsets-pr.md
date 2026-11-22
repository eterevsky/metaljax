# Branch `fix-0.32.4/reduce-large-offsets` — test-only

Old: viewflags 0022: #4549 (8a582bf99 -> 0840c42a, v0.32.4; code reverse-applies) + fork test 7f75b47cc.

#4549 is in the base: dropped.

Fork test re-attached; placed after upstream test_large_offsets (hand-resolved, test file only).

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_large_offsets_short_rows` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
