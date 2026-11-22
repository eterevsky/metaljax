# Branch `fix-0.32.4/norm-softmax-grid-slices` — upstream cherry-pick + fork test

Old: viewflags 0019: backport 1fb60b933 of #4717 + fork test 66065f92a.

#4717 (b996a43f), main only: original cherry-picked -x (clean); fork test re-attached clean.

`test_norm_rows_past_32bit_grid` needs more than 16 GB on the CPU device (killed by the watchdog on both arms there; passes on the GPU). Consider gating it to the GPU before sending upstream.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_norm_rows_past_32bit_grid` | 3xFAIL | ok | KILLED>16G | KILLED>16G |
| `test_softmax_logsumexp_rows_past_32bit_grid` | 4xFAIL | 2xok | ok | 2xok |
| `test_softmax` | FAIL 2xok | 3xok | 2xok | 3xok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
