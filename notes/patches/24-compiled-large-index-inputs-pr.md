# Branch `fix-0.32.4/compiled-large-index-inputs` — carried clean

Old: viewflags 0030: fork 15e157e97.

Fork-only fix.

Code clean; test union with upstream test_compile additions (test file only).

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_compile_strided_input_past_2_32` | FAIL | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
