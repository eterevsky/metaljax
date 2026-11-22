# Branch `fix-0.32.4/reduce-dispatch-grid-overflow` — test-only

Old: viewflags 0018: #4437 (1588b4c58 -> 9cb9c06f, v0.32.4; code reverse-applies on the tag) + fork test 56a4765f7.

#4437 is in the base: dropped.

Fork commit "Run test_init_reduce_large_output on the GPU stream" carried clean.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_init_reduce_large_output` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
