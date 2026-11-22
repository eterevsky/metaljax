# Branch `fix-0.32.4/fft-partial-threadgroup-bounds` — upstream cherry-pick

Old: viewflags 0017: backport d7cebeec6 of #4740.

#4740 (56c2bf92), main only: original cherry-picked -x (clean).

Upstream test included.

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_fft_partial_threadgroup_bounds` | 2xFAIL | ok | 2xFAIL | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
