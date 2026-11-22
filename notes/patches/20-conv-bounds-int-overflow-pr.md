# Branch `fix-0.32.4/conv-bounds-int-overflow` — test-only

Old: viewflags 0024: #4672 (3a2b4fdae -> 8295d5e5, v0.32.4; code reverse-applies) + fork test fdb47ca18.

#4672 is in the base: dropped.

Fork test carried clean.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_conv2d_filter_wider_than_32768` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
