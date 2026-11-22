# Branch `fix-0.32.4/irfft-bluestein-dc` — carried clean

Old: viewflags 0020: fork e4759c5ac.

Fork-only fix (upstream main has the same code).

Commit unchanged.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_irfft_non_hermitian_bluestein` | 10xFAIL | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
