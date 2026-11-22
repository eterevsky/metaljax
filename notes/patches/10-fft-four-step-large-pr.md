# Branch `fix-0.32.4/fft-four-step-large` — test-only

Old: viewflags 0014: #4013 (6c2f32716 -> upstream 47bbfe8f, v0.32.1, patch-id identical) + fork test f3061e887.

#4013 is in the base: dropped.

Fork commit "Run test_fft_too_large on the GPU stream" carried clean (it makes the existing upstream test exercise the Metal FFT).

## Tests (MLX suite, test files from vendor/0.32.4)

| test | vanilla gpu | fork gpu | vanilla cpu | fork cpu |
|---|---|---|---|---|
| `test_fft_too_large` | ok | ok | ok | ok |

Statuses: one entry per result line (a passing subtest prints nothing; "2x"
= the module run plus the per-test rerun after a module abort).
